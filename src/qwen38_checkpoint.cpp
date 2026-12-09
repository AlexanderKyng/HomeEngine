#include "homeengine/qwen38_checkpoint.hpp"

#include "homeengine/model_loader.hpp"
#include "homeengine/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace homeengine::runtime {
namespace {

struct JsonValue {
    using Object = std::map<std::string, JsonValue, std::less<>>;
    using Array = std::vector<JsonValue>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> value;
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input, std::string source_name = "config.json")
        : input_(input), source_name_(std::move(source_name)) {}

    JsonValue parse() {
        skip_space();
        auto result = parse_value();
        skip_space();
        if (position_ != input_.size()) fail("trailing data");
        return result;
    }

private:
    [[noreturn]] void fail(const char* message) const {
        throw std::runtime_error("invalid " + source_name_ + " at byte " +
                                 std::to_string(position_) + ": " + message);
    }

    void skip_space() {
        while (position_ < input_.size() &&
               (input_[position_] == ' ' || input_[position_] == '\n' ||
                input_[position_] == '\r' || input_[position_] == '\t')) ++position_;
    }

    bool consume(char c) {
        if (position_ < input_.size() && input_[position_] == c) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) fail("unexpected character");
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (position_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[position_++]);
            if (c == '"') return out;
            if (c < 0x20) fail("control character in string");
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (position_ == input_.size()) fail("truncated string escape");
            switch (input_[position_++]) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (input_.size() - position_ < 4) fail("truncated unicode escape");
                    unsigned codepoint = 0;
                    for (int i = 0; i < 4; ++i) {
                        const char digit = input_[position_++];
                        codepoint <<= 4;
                        if (digit >= '0' && digit <= '9') codepoint |= static_cast<unsigned>(digit - '0');
                        else if (digit >= 'a' && digit <= 'f') codepoint |= static_cast<unsigned>(digit - 'a' + 10);
                        else if (digit >= 'A' && digit <= 'F') codepoint |= static_cast<unsigned>(digit - 'A' + 10);
                        else fail("invalid unicode escape");
                    }
                    if (codepoint <= 0x7f) out.push_back(static_cast<char>(codepoint));
                    else if (codepoint <= 0x7ff) {
                        out.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
                        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
                    } else {
                        out.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
                        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
                    }
                    break;
                }
                default: fail("invalid string escape");
            }
        }
        fail("unterminated string");
    }

    JsonValue parse_number() {
        const std::size_t begin = position_;
        if (consume('-')) {}
        while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
        if (consume('.')) {
            const auto fraction = position_;
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
            if (fraction == position_) fail("invalid number fraction");
        }
        if (position_ < input_.size() && (input_[position_] == 'e' || input_[position_] == 'E')) {
            ++position_;
            if (position_ < input_.size() && (input_[position_] == '+' || input_[position_] == '-')) ++position_;
            const auto exponent = position_;
            while (position_ < input_.size() && input_[position_] >= '0' && input_[position_] <= '9') ++position_;
            if (exponent == position_) fail("invalid number exponent");
        }
        if (begin == position_) fail("invalid value");
        const std::string token(input_.substr(begin, position_ - begin));
        std::size_t parsed = 0;
        const double number = std::stod(token, &parsed);
        if (parsed != token.size() || !std::isfinite(number)) fail("invalid number");
        return JsonValue{number};
    }

    JsonValue parse_value() {
        skip_space();
        if (position_ == input_.size()) fail("expected value");
        if (input_[position_] == '"') return JsonValue{parse_string()};
        if (consume('{')) {
            JsonValue::Object object;
            skip_space();
            if (consume('}')) return JsonValue{std::move(object)};
            do {
                skip_space();
                if (position_ == input_.size() || input_[position_] != '"') fail("object key must be a string");
                auto key = parse_string();
                skip_space();
                expect(':');
                if (!object.emplace(std::move(key), parse_value()).second) fail("duplicate object key");
                skip_space();
            } while (consume(','));
            expect('}');
            return JsonValue{std::move(object)};
        }
        if (consume('[')) {
            JsonValue::Array array;
            skip_space();
            if (consume(']')) return JsonValue{std::move(array)};
            do {
                array.push_back(parse_value());
                skip_space();
            } while (consume(','));
            expect(']');
            return JsonValue{std::move(array)};
        }
        if (input_.substr(position_, 4) == "true") {
            position_ += 4;
            return JsonValue{true};
        }
        if (input_.substr(position_, 5) == "false") {
            position_ += 5;
            return JsonValue{false};
        }
        if (input_.substr(position_, 4) == "null") {
            position_ += 4;
            return JsonValue{nullptr};
        }
        return parse_number();
    }

    std::string_view input_;
    std::string source_name_;
    std::size_t position_ = 0;
};

const JsonValue::Object& object(const JsonValue& value, const char* name) {
    if (const auto* result = std::get_if<JsonValue::Object>(&value.value)) return *result;
    throw std::runtime_error(std::string("config.json field must be an object: ") + name);
}

const JsonValue::Array& array(const JsonValue& value, const char* name) {
    if (const auto* result = std::get_if<JsonValue::Array>(&value.value)) return *result;
    throw std::runtime_error(std::string("config.json field must be an array: ") + name);
}

const JsonValue& required(const JsonValue::Object& fields, std::string_view name) {
    const auto it = fields.find(name);
    if (it == fields.end()) throw std::runtime_error("config.json missing field: " + std::string(name));
    return it->second;
}

std::string string_value(const JsonValue& value, const char* name) {
    if (const auto* result = std::get_if<std::string>(&value.value)) return *result;
    throw std::runtime_error(std::string("config.json field must be a string: ") + name);
}

int int_value_of(const JsonValue& value) {
    const auto* number = std::get_if<double>(&value.value);
    if (number == nullptr || std::floor(*number) != *number || *number < 1 ||
        *number > std::numeric_limits<int>::max()) {
        throw std::runtime_error("config.json field must be a positive integer");
    }
    return static_cast<int>(*number);
}

int int_value(const JsonValue::Object& fields, std::string_view name) {
    const auto& value = required(fields, name);
    const auto* number = std::get_if<double>(&value.value);
    if (number == nullptr || std::floor(*number) != *number || *number < 1 ||
        *number > std::numeric_limits<int>::max()) {
        throw std::runtime_error("config.json field must be a positive integer: " + std::string(name));
    }
    return static_cast<int>(*number);
}

float float_value(const JsonValue::Object& fields, std::string_view name) {
    const auto& value = required(fields, name);
    const auto* number = std::get_if<double>(&value.value);
    if (number == nullptr || !std::isfinite(*number) || *number <= 0 ||
        *number > std::numeric_limits<float>::max()) {
        throw std::runtime_error("config.json field must be a positive number: " + std::string(name));
    }
    return static_cast<float>(*number);
}

bool bool_value(const JsonValue::Object& fields, std::string_view name) {
    const auto& value = required(fields, name);
    if (const auto* result = std::get_if<bool>(&value.value)) return *result;
    throw std::runtime_error("config.json field must be a boolean: " + std::string(name));
}

bool optional_bool_value(const JsonValue::Object& primary, const JsonValue::Object& secondary,
                         std::string_view name) {
    if (const auto it = primary.find(name); it != primary.end()) {
        if (const auto* result = std::get_if<bool>(&it->second.value)) return *result;
        throw std::runtime_error("config.json field must be a boolean: " + std::string(name));
    }
    return bool_value(secondary, name);
}

std::optional<double> optional_positive_double(const JsonValue::Object& fields, std::string_view name) {
    const auto it = fields.find(name);
    if (it == fields.end()) return std::nullopt;
    const auto* number = std::get_if<double>(&it->second.value);
    if (number == nullptr || !std::isfinite(*number) || *number <= 0.0) {
        throw std::runtime_error("config.json field must be a positive number: " + std::string(name));
    }
    return *number;
}

std::filesystem::path resolve_checkpoint_candidate(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) return path;
    if (std::filesystem::exists(path / "config.json") ||
        std::filesystem::exists(path / "model.safetensors.index.json")) {
        return path;
    }
    const auto nested = path / "checkpoint";
    if (std::filesystem::exists(nested / "config.json") ||
        std::filesystem::exists(nested / "model.safetensors.index.json")) {
        return nested;
    }
    return path;
}

std::string read_text_file(const std::filesystem::path& path, const char* label) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("cannot open ") + label + ": " + path.string());
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

JsonValue read_json_file(const std::filesystem::path& path, const char* label) {
    const std::string contents = read_text_file(path, label);
    return JsonParser(contents, label).parse();
}

std::map<std::string, std::string> parse_weight_map(const std::filesystem::path& index_path) {
    const auto parsed = read_json_file(index_path, "model.safetensors.index.json");
    const auto& root = object(parsed, "model.safetensors.index.json");
    const auto it = root.find("weight_map");
    if (it == root.end()) {
        throw std::runtime_error("model.safetensors.index.json missing weight_map");
    }
    const auto& wmap_obj = object(it->second, "weight_map");
    if (wmap_obj.empty()) {
        throw std::runtime_error("empty weight_map in " + index_path.string());
    }
    std::map<std::string, std::string> weight_map;
    for (const auto& [tensor_name, shard_val] : wmap_obj) {
        const auto shard = string_value(shard_val, "weight_map[]");
        if (shard.empty()) {
            throw std::runtime_error("empty shard path in weight_map for tensor: " + tensor_name);
        }
        weight_map.emplace(tensor_name, shard);
    }
    return weight_map;
}

void validate_layer_pattern(const JsonValue::Object& text, Qwen38CheckpointInfo& result) {
    const auto& kinds = array(required(text, "layer_types"), "text_config.layer_types");
    if (static_cast<int>(kinds.size()) != result.num_hidden_layers) {
        throw std::runtime_error("config.json layer_types length does not match num_hidden_layers");
    }
    result.layer_kinds.clear();
    result.layer_kinds.reserve(kinds.size());
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        const auto kind = string_value(kinds[i], "text_config.layer_types[]");
        const auto expected = (i % static_cast<std::size_t>(result.full_attention_interval) ==
                               static_cast<std::size_t>(result.full_attention_interval - 1))
            ? Qwen38CheckpointLayerKind::FullAttention : Qwen38CheckpointLayerKind::Gdn;
        const bool actual_full = kind == "full_attention";
        const bool actual_gdn = kind == "linear_attention";
        if ((!actual_full && !actual_gdn) ||
            actual_full != (expected == Qwen38CheckpointLayerKind::FullAttention)) {
            throw std::runtime_error("config.json layer_types does not match the supported 3-GDN/1-attention pattern at layer " +
                                     std::to_string(i));
        }
        result.layer_kinds.push_back(expected);
    }
}

void expect_tensor(const CheckpointStore& store, const std::string& key,
                   safetensors::DType dtype, std::initializer_list<std::uint64_t> shape) {
    store.validate_tensor(key, dtype, shape);
}

void expect_float_tensor(const CheckpointStore& store, const std::string& key,
                         std::initializer_list<std::uint64_t> shape) {
    const auto& info = store.info(key);
    if (info.dtype != safetensors::DType::F16 && info.dtype != safetensors::DType::BF16) {
        throw std::runtime_error("expected F16 or BF16 tensor: " + key);
    }
    if (info.shape.size() != shape.size() || !std::equal(info.shape.begin(), info.shape.end(), shape.begin())) {
        throw std::runtime_error("unexpected tensor shape: " + key);
    }
}

void validate_exl3_projection(const CheckpointStore& store, const std::string& base, int k, int n) {
    if (k <= 0 || n <= 0 || (k % 128) != 0 || (n % 128) != 0) {
        throw std::runtime_error("EXL3 projection dimensions must be positive multiples of 128 (H128): " + base);
    }
    const auto trellis_key = base + ".trellis";
    const auto suh_key = base + ".suh";
    const auto svh_key = base + ".svh";
    const auto mul_key = base + ".mul1";
    const auto& trellis = store.info(trellis_key);
    if (trellis.dtype != safetensors::DType::I16 || trellis.shape.size() != 3 ||
        trellis.shape[0] != static_cast<std::uint64_t>(k / 16) ||
        trellis.shape[1] != static_cast<std::uint64_t>(n / 16) ||
        trellis.shape[2] > 128 || trellis.shape[2] % 8 != 0) {
        throw std::runtime_error("unexpected EXL3 trellis geometry: " + trellis_key);
    }
    const auto tile_width = trellis.shape[2];
    const auto bits = tile_width / 16;
    const auto remainder = tile_width % 16;
    if (!((remainder == 0 && bits >= 1 && bits <= 8) ||
          (remainder == 8 && bits >= 1 && bits <= 3))) {
        throw std::runtime_error("unsupported EXL3 trellis tile width: " + trellis_key);
    }
    expect_tensor(store, suh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(k)});
    expect_tensor(store, svh_key, safetensors::DType::F16, {static_cast<std::uint64_t>(n)});
    expect_tensor(store, mul_key, safetensors::DType::I32, {});
    const auto bytes = store.load_cpu(mul_key);
    if (bytes.size() != sizeof(std::uint32_t)) throw std::runtime_error("invalid EXL3 mul1 tensor size: " + mul_key);
    std::uint32_t multiplier = 0;
    std::memcpy(&multiplier, bytes.data(), sizeof(multiplier));
    if (multiplier != 0x83dcd12du) throw std::runtime_error("unsupported EXL3 codebook in " + base);
}

void expect_bf16_linear(const CheckpointStore& store, const std::string& base, int k, int n) {
    expect_tensor(store, base + ".weight", safetensors::DType::BF16,
                  {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)});
    if (store.contains(base + ".trellis") || store.contains(base + ".suh") ||
        store.contains(base + ".svh") || store.contains(base + ".mul1")) {
        throw std::runtime_error("BF16 checkpoint unexpectedly contains EXL3 tensors for " + base);
    }
}

// Accepts either an EXL3 projection (mul1/trellis/suh/svh) or a BF16 weight [n, k].
void validate_exl3_projection_or_bf16(const CheckpointStore& store, const std::string& base, int k, int n,
                                      bool exl3) {
    if (exl3) {
        validate_exl3_projection(store, base, k, n);
    } else {
        expect_tensor(store, base + ".weight", safetensors::DType::BF16,
                      {static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)});
    }
}

void expect_exl3_linear(const CheckpointStore& store, const std::string& base, int k, int n) {
    validate_exl3_projection(store, base, k, n);
    if (store.contains(base + ".weight")) {
        throw std::runtime_error("EXL3 checkpoint unexpectedly contains dense weight for " + base);
    }
}

bool is_qwen36_exl3_h128_aligned(const Qwen38CheckpointInfo& info) {
    const std::array<int, 8> dims = {
        info.hidden_size,
        info.vocab_size,
        info.num_attention_heads * info.head_dim,
        info.num_key_value_heads * info.head_dim,
        info.linear_num_key_heads * info.linear_key_head_dim * 2 +
            info.linear_num_value_heads * info.linear_value_head_dim,
        info.linear_num_value_heads * info.linear_value_head_dim,
        info.moe_intermediate_size,
        info.shared_expert_intermediate_size,
    };
    return std::all_of(dims.begin(), dims.end(), [](int d) { return d > 0 && (d % 128) == 0; });
}

bool is_qwen36_tp2_compatible(const Qwen38CheckpointInfo& info) {
    if (info.hidden_size <= 0 || (info.hidden_size % 2) != 0 ||
        info.vocab_size <= 0 || (info.vocab_size % 2) != 0 ||
        info.num_attention_heads <= 0 || (info.num_attention_heads % 2) != 0 ||
        info.num_key_value_heads <= 0 || (info.num_key_value_heads % 2) != 0 ||
        info.linear_num_key_heads <= 0 || (info.linear_num_key_heads % 2) != 0 ||
        info.linear_num_value_heads <= 0 || (info.linear_num_value_heads % 2) != 0 ||
        info.num_experts <= 0 || (info.num_experts % 2) != 0 ||
        info.moe_intermediate_size <= 0 || (info.moe_intermediate_size % 2) != 0 ||
        info.shared_expert_intermediate_size <= 0 || (info.shared_expert_intermediate_size % 2) != 0) {
        return false;
    }
    const std::array<int, 7> shard_widths = {
        info.vocab_size / 2,
        (info.num_attention_heads / 2) * info.head_dim,
        (info.num_key_value_heads / 2) * info.head_dim,
        (info.linear_num_key_heads / 2) * info.linear_key_head_dim * 2 +
            (info.linear_num_value_heads / 2) * info.linear_value_head_dim,
        (info.linear_num_value_heads / 2) * info.linear_value_head_dim,
        info.moe_intermediate_size / 2,
        info.shared_expert_intermediate_size / 2,
    };
    return std::all_of(shard_widths.begin(), shard_widths.end(),
                       [](int w) { return w > 0 && (w % 128) == 0; });
}

void validate_dense_27b(const CheckpointStore& store, Qwen38CheckpointInfo& info) {
    const auto H = static_cast<std::uint64_t>(info.hidden_size);
    const auto V = static_cast<std::uint64_t>(info.vocab_size);
    expect_tensor(store, "model.language_model.embed_tokens.weight", safetensors::DType::BF16, {V, H});
    expect_tensor(store, "model.language_model.norm.weight", safetensors::DType::BF16, {H});
    validate_exl3_projection(store, "lm_head", info.hidden_size, info.vocab_size);

    for (int layer = 0; layer < info.num_hidden_layers; ++layer) {
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        expect_tensor(store, prefix + "input_layernorm.weight", safetensors::DType::BF16, {H});
        expect_tensor(store, prefix + "post_attention_layernorm.weight", safetensors::DType::BF16, {H});

        if (info.layer_kinds[static_cast<std::size_t>(layer)] == Qwen38CheckpointLayerKind::Gdn) {
            validate_exl3_projection(store, prefix + "linear_attn.in_proj_qkv", 5120, 10240);
            validate_exl3_projection(store, prefix + "linear_attn.in_proj_z", 5120, 6144);
            validate_exl3_projection(store, prefix + "linear_attn.out_proj", 6144, 5120);
            expect_float_tensor(store, prefix + "linear_attn.in_proj_a.weight", {48, H});
            expect_float_tensor(store, prefix + "linear_attn.in_proj_b.weight", {48, H});
            if (store.contains(prefix + "linear_attn.in_proj_a.trellis") ||
                store.contains(prefix + "linear_attn.in_proj_b.trellis")) {
                throw std::runtime_error("GDN in_proj_a/in_proj_b must be stored as dense weights at layer " +
                                         std::to_string(layer));
            }
            expect_tensor(store, prefix + "linear_attn.conv1d.weight", safetensors::DType::BF16,
                          {10240, 1, 4});
            expect_tensor(store, prefix + "linear_attn.A_log", safetensors::DType::BF16, {48});
            expect_tensor(store, prefix + "linear_attn.dt_bias", safetensors::DType::BF16, {48});
            expect_tensor(store, prefix + "linear_attn.norm.weight", safetensors::DType::BF16, {128});
        } else {
            validate_exl3_projection(store, prefix + "self_attn.q_proj", 5120, 12288);
            validate_exl3_projection(store, prefix + "self_attn.k_proj", 5120, 1024);
            validate_exl3_projection(store, prefix + "self_attn.v_proj", 5120, 1024);
            validate_exl3_projection(store, prefix + "self_attn.o_proj", 6144, 5120);
            expect_tensor(store, prefix + "self_attn.q_norm.weight", safetensors::DType::BF16, {256});
            expect_tensor(store, prefix + "self_attn.k_norm.weight", safetensors::DType::BF16, {256});
        }

        validate_exl3_projection(store, prefix + "mlp.gate_proj", 5120, 17408);
        validate_exl3_projection(store, prefix + "mlp.up_proj", 5120, 17408);
        validate_exl3_projection(store, prefix + "mlp.down_proj", 17408, 5120);
    }

    if (store.contains("model.language_model.layers.1.ple.key_proj.weight") ||
        store.contains("model.language_model.layers.1.attn_hyper_connection.hc_norm.weight")) {
        throw std::runtime_error("27B dense checkpoint contains Flash-Next-only tensors");
    }
    info.weight_format = Qwen38WeightFormat::Exl3;
    info.exl3_h128_aligned = true;
    info.tp2_compatible = true;
}

void validate_flash_next(const CheckpointStore& store, Qwen38CheckpointInfo& info) {
    const auto H = static_cast<std::uint64_t>(info.hidden_size);
    const auto V = static_cast<std::uint64_t>(info.vocab_size);
    expect_tensor(store, "model.language_model.embed_tokens.weight", safetensors::DType::BF16, {V, H});
    expect_tensor(store, "model.language_model.layers.1.ple.key_proj.weight", safetensors::DType::F16,
                  {H * 4, H});
    expect_tensor(store, "model.language_model.layers.1.ple.value_proj.weight", safetensors::DType::F16,
                  {H, H});
    expect_tensor(store, "model.language_model.hyper_connection_mixer.hc_norm.weight",
                  safetensors::DType::F16, {H * 4});
    if (store.contains("model.language_model.layers.63.input_layernorm.weight")) {
        throw std::runtime_error("Flash-Next checkpoint unexpectedly contains a layer 63 tensor");
    }
    if (store.contains("lm_head.trellis")) {
        info.weight_format = Qwen38WeightFormat::Exl3;
        info.exl3_h128_aligned = true;
    } else if (store.contains("lm_head.weight")) {
        info.weight_format = Qwen38WeightFormat::Bf16;
    }
}

Qwen38WeightFormat detect_qwen36_weight_format(const CheckpointStore& store) {
    const bool has_bf16_lm_head = store.contains("lm_head.weight");
    const bool has_exl3_lm_head = store.contains("lm_head.trellis");
    const bool has_bf16_experts =
        store.contains("model.language_model.layers.0.mlp.experts.gate_up_proj") ||
        store.contains("model.language_model.layers.0.mlp.experts.down_proj");
    const bool has_exl3_experts =
        store.contains("model.language_model.layers.0.mlp.experts.0.gate_proj.trellis") ||
        store.contains("model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis");

    if ((has_bf16_lm_head || has_bf16_experts) && (has_exl3_lm_head || has_exl3_experts)) {
        throw std::runtime_error("Qwen3.6-35B-A3B checkpoint mixes BF16 and EXL3 tensor schemas");
    }
    if (has_bf16_lm_head && has_bf16_experts && !has_exl3_lm_head && !has_exl3_experts) {
        return Qwen38WeightFormat::Bf16;
    }
    if (has_exl3_lm_head && has_exl3_experts && !has_bf16_lm_head && !has_bf16_experts) {
        return Qwen38WeightFormat::Exl3;
    }
    throw std::runtime_error("Qwen3.6-35B-A3B checkpoint format is neither valid BF16 nor valid EXL3");
}

void validate_qwen36_layer_tensors(const CheckpointStore& store,
                                   int layer,
                                   Qwen38CheckpointLayerKind kind,
                                   Qwen38WeightFormat format,
                                   const Qwen38CheckpointInfo& info,
                                   bool allow_missing_tensors) {
    const auto H = static_cast<std::uint64_t>(info.hidden_size);
    const auto E = static_cast<std::uint64_t>(info.num_experts);
    const auto Inter = static_cast<std::uint64_t>(info.moe_intermediate_size);
    const auto SharedInter = static_cast<std::uint64_t>(info.shared_expert_intermediate_size);
    const auto gdn_qk_dim = info.linear_num_key_heads * info.linear_key_head_dim;
    const auto gdn_v_dim = info.linear_num_value_heads * info.linear_value_head_dim;
    const auto gdn_qkv_dim = 2 * gdn_qk_dim + gdn_v_dim;
    const auto attn_q_dim = info.num_attention_heads * info.head_dim;
    const auto attn_q_gate_dim = 2 * attn_q_dim;
    const auto attn_kv_dim = info.num_key_value_heads * info.head_dim;

    auto check_float = [&](const std::string& key, std::initializer_list<std::uint64_t> shape) {
        if (allow_missing_tensors && !store.contains(key)) return;
        if (format == Qwen38WeightFormat::Bf16) {
            expect_tensor(store, key, safetensors::DType::BF16, shape);
        } else {
            expect_float_tensor(store, key, shape);
        }
    };

    auto check_linear = [&](const std::string& base, int k, int n) {
        if (format == Qwen38WeightFormat::Bf16) {
            if (allow_missing_tensors && !store.contains(base + ".weight") &&
                !store.contains(base + ".trellis")) {
                return;
            }
            expect_bf16_linear(store, base, k, n);
        } else {
            if (allow_missing_tensors && !store.contains(base + ".trellis") &&
                !store.contains(base + ".weight")) {
                return;
            }
            expect_exl3_linear(store, base, k, n);
        }
    };

    const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".";
    check_float(prefix + "input_layernorm.weight", {H});
    check_float(prefix + "post_attention_layernorm.weight", {H});

    if (kind == Qwen38CheckpointLayerKind::Gdn) {
        if (store.contains(prefix + "self_attn.q_proj.weight") ||
            store.contains(prefix + "self_attn.q_proj.trellis")) {
            throw std::runtime_error("Qwen3.6-35B-A3B GDN layer unexpectedly contains self_attn tensors at layer " +
                                     std::to_string(layer));
        }
        check_linear(prefix + "linear_attn.in_proj_qkv", info.hidden_size, gdn_qkv_dim);
        check_linear(prefix + "linear_attn.in_proj_z", info.hidden_size, gdn_v_dim);
        check_linear(prefix + "linear_attn.out_proj", gdn_v_dim, info.hidden_size);

        check_float(prefix + "linear_attn.in_proj_a.weight",
                    {static_cast<std::uint64_t>(info.linear_num_value_heads), H});
        check_float(prefix + "linear_attn.in_proj_b.weight",
                    {static_cast<std::uint64_t>(info.linear_num_value_heads), H});
        if (store.contains(prefix + "linear_attn.in_proj_a.trellis") ||
            store.contains(prefix + "linear_attn.in_proj_b.trellis")) {
            throw std::runtime_error("GDN in_proj_a/in_proj_b must be dense weights at layer " +
                                     std::to_string(layer));
        }
        check_float(prefix + "linear_attn.conv1d.weight",
                    {static_cast<std::uint64_t>(gdn_qkv_dim), 1,
                     static_cast<std::uint64_t>(info.linear_conv_kernel_dim)});
        check_float(prefix + "linear_attn.A_log",
                    {static_cast<std::uint64_t>(info.linear_num_value_heads)});
        check_float(prefix + "linear_attn.dt_bias",
                    {static_cast<std::uint64_t>(info.linear_num_value_heads)});
        check_float(prefix + "linear_attn.norm.weight",
                    {static_cast<std::uint64_t>(info.linear_value_head_dim)});
    } else {
        if (store.contains(prefix + "linear_attn.in_proj_qkv.weight") ||
            store.contains(prefix + "linear_attn.in_proj_qkv.trellis")) {
            throw std::runtime_error("Qwen3.6-35B-A3B full-attention layer unexpectedly contains linear_attn tensors at layer " +
                                     std::to_string(layer));
        }
        check_linear(prefix + "self_attn.q_proj", info.hidden_size, attn_q_gate_dim);
        check_linear(prefix + "self_attn.k_proj", info.hidden_size, attn_kv_dim);
        check_linear(prefix + "self_attn.v_proj", info.hidden_size, attn_kv_dim);
        check_linear(prefix + "self_attn.o_proj", attn_q_dim, info.hidden_size);
        check_float(prefix + "self_attn.q_norm.weight", {static_cast<std::uint64_t>(info.head_dim)});
        check_float(prefix + "self_attn.k_norm.weight", {static_cast<std::uint64_t>(info.head_dim)});
    }

    check_float(prefix + "mlp.gate.weight", {E, H});
    check_float(prefix + "mlp.shared_expert_gate.weight", {1, H});
    if (store.contains(prefix + "mlp.gate.trellis") ||
        store.contains(prefix + "mlp.shared_expert_gate.trellis")) {
        throw std::runtime_error("MoE router/shared_expert_gate must be dense weights at layer " +
                                 std::to_string(layer));
    }

    check_linear(prefix + "mlp.shared_expert.gate_proj", info.hidden_size, info.shared_expert_intermediate_size);
    check_linear(prefix + "mlp.shared_expert.up_proj", info.hidden_size, info.shared_expert_intermediate_size);
    check_linear(prefix + "mlp.shared_expert.down_proj", info.shared_expert_intermediate_size, info.hidden_size);

    if (format == Qwen38WeightFormat::Bf16) {
        if (!allow_missing_tensors || store.contains(prefix + "mlp.experts.gate_up_proj")) {
            expect_tensor(store, prefix + "mlp.experts.gate_up_proj", safetensors::DType::BF16,
                          {E, 2 * Inter, H});
        }
        if (!allow_missing_tensors || store.contains(prefix + "mlp.experts.down_proj")) {
            expect_tensor(store, prefix + "mlp.experts.down_proj", safetensors::DType::BF16,
                          {E, H, Inter});
        }
        if (store.contains(prefix + "mlp.experts.0.gate_proj.trellis")) {
            throw std::runtime_error("BF16 MoE layer unexpectedly contains EXL3 expert tensors at layer " +
                                     std::to_string(layer));
        }
    } else {
        if (store.contains(prefix + "mlp.experts.gate_up_proj") ||
            store.contains(prefix + "mlp.experts.down_proj")) {
            throw std::runtime_error("EXL3 MoE layer unexpectedly contains stacked BF16 expert tensors at layer " +
                                     std::to_string(layer));
        }
        for (int e = 0; e < info.num_experts; ++e) {
            const std::string ep = prefix + "mlp.experts." + std::to_string(e) + ".";
            check_linear(ep + "gate_proj", info.hidden_size, info.moe_intermediate_size);
            check_linear(ep + "up_proj", info.hidden_size, info.moe_intermediate_size);
            check_linear(ep + "down_proj", info.moe_intermediate_size, info.hidden_size);
        }
    }
    (void)SharedInter;
}

void validate_qwen4_35b_a3b(const CheckpointStore& store, Qwen38CheckpointInfo& info) {
    const auto H = static_cast<std::uint64_t>(info.hidden_size);
    const auto V = static_cast<std::uint64_t>(info.vocab_size);
    const auto HC = static_cast<std::uint64_t>(info.hc_count);
    const int H_i = info.hidden_size;
    // lm_head decides the weight format (EXL3 mul1/trellis/suh/svh vs BF16 weight).
    if (store.contains("lm_head.trellis")) {
        info.weight_format = Qwen38WeightFormat::Exl3;
        info.exl3_h128_aligned = true;
    } else if (store.contains("lm_head.weight")) {
        info.weight_format = Qwen38WeightFormat::Bf16;
    } else {
        throw std::runtime_error("Qwen4-35B-A3B checkpoint has neither BF16 nor EXL3 lm_head");
    }
    const bool exl3 = info.weight_format == Qwen38WeightFormat::Exl3;
    validate_exl3_projection_or_bf16(store, "lm_head", H_i, info.vocab_size, exl3);

    // Token embedding: BF16 weight, or EXL3 ngram-ring codec (trellis + signs).
    if (store.contains("model.language_model.embed_tokens.weight")) {
        expect_tensor(store, "model.language_model.embed_tokens.weight", safetensors::DType::BF16, {V, H});
    } else if (store.contains("model.language_model.embed_tokens.trellis")) {
        const auto& trellis = store.info("model.language_model.embed_tokens.trellis");
        const auto& signs = store.info("model.language_model.embed_tokens.signs");
        const std::uint64_t groups = (H + 255) / 256;  // 256-wide rings, zero-padded
        if (trellis.dtype != safetensors::DType::I16 || trellis.shape.size() != 2 ||
            trellis.shape[0] != V || trellis.shape[1] % groups != 0 ||
            ((trellis.shape[1] / groups - 1) % 16) != 0) {
            throw std::runtime_error("unexpected EXL3 embedding trellis geometry: model.language_model.embed_tokens.trellis");
        }
        if (signs.dtype != safetensors::DType::F16 || signs.shape.size() != 2 ||
            signs.shape[0] != groups || signs.shape[1] != 256) {
            throw std::runtime_error("unexpected EXL3 embedding signs geometry: model.language_model.embed_tokens.signs");
        }
    } else {
        throw std::runtime_error("Qwen4-35B-A3B checkpoint has neither BF16 nor EXL3 token embedding");
    }

    // PLE/Engram lives at 1-based layer 2 -> 0-based index 1 (stays unquantized).
    expect_float_tensor(store, "model.language_model.layers.1.ple.key_proj.weight", {H * HC, H});
    expect_float_tensor(store, "model.language_model.layers.1.ple.value_proj.weight", {H, H});
    expect_float_tensor(store, "model.language_model.hyper_connection_mixer.hc_norm.weight", {H * HC});

    const int kv = info.num_key_value_heads * info.head_dim;       // 512
    const int q = 2 * info.num_attention_heads * info.head_dim;     // q + output gate
    const int z = info.linear_num_value_heads * info.linear_value_head_dim;  // 2H
    const int moe = info.moe_intermediate_size;

    for (int layer = 0; layer < info.num_hidden_layers; ++layer) {
        const std::string L = "model.language_model.layers." + std::to_string(layer) + ".";
        // HyperConnections on every text layer (small, stay unquantized).
        expect_float_tensor(store, L + "attn_hyper_connection.hc_norm.weight", {H * HC});
        expect_float_tensor(store, L + "mlp_hyper_connection.hc_norm.weight", {H * HC});
        expect_float_tensor(store, L + "attn_hyper_connection.block_inject_weight.weight", {HC, H * HC});
        expect_float_tensor(store, L + "mlp_hyper_connection.block_inject_weight.weight", {HC, H * HC});
        // MoE router stays BF16.
        expect_float_tensor(store, L + "mlp.gate.weight",
                            {static_cast<std::uint64_t>(info.num_experts), H});
        // Shared expert: BF16 or EXL3 per checkpoint format.
        validate_exl3_projection_or_bf16(store, L + "mlp.shared_expert.gate_proj", H_i, moe, exl3);
        validate_exl3_projection_or_bf16(store, L + "mlp.shared_expert.up_proj", H_i, moe, exl3);
        validate_exl3_projection_or_bf16(store, L + "mlp.shared_expert.down_proj", moe, H_i, exl3);
        expect_float_tensor(store, L + "mlp.shared_expert_gate.weight", {1, H});

        const bool gdn = info.layer_kinds[static_cast<std::size_t>(layer)] == Qwen38CheckpointLayerKind::Gdn;
        if (gdn) {
            validate_exl3_projection_or_bf16(store, L + "linear_attn.in_proj_qkv", H_i, 4 * H_i, exl3);
            validate_exl3_projection_or_bf16(store, L + "linear_attn.in_proj_z", H_i, z, exl3);
            validate_exl3_projection_or_bf16(store, L + "linear_attn.out_proj", z, H_i, exl3);
            expect_float_tensor(store, L + "linear_attn.norm.weight",
                                {static_cast<std::uint64_t>(info.linear_key_head_dim)});
            expect_float_tensor(store, L + "linear_attn.in_proj_a.weight",
                                {static_cast<std::uint64_t>(info.linear_num_value_heads), H});
            expect_float_tensor(store, L + "linear_attn.in_proj_b.weight",
                                {static_cast<std::uint64_t>(info.linear_num_value_heads), H});
            expect_float_tensor(store, L + "linear_attn.conv1d.weight",
                                {static_cast<std::uint64_t>(4 * H_i), 1, 4});
            expect_float_tensor(store, L + "linear_attn.A_log", {static_cast<std::uint64_t>(info.linear_num_value_heads)});
            expect_float_tensor(store, L + "linear_attn.dt_bias", {static_cast<std::uint64_t>(info.linear_num_value_heads)});
        } else {
            validate_exl3_projection_or_bf16(store, L + "self_attn.q_proj", H_i, q, exl3);
            validate_exl3_projection_or_bf16(store, L + "self_attn.k_proj", H_i, kv, exl3);
            validate_exl3_projection_or_bf16(store, L + "self_attn.v_proj", H_i, kv, exl3);
            validate_exl3_projection_or_bf16(store, L + "self_attn.o_proj", q / 2, H_i, exl3);
            expect_float_tensor(store, L + "self_attn.q_norm.weight", {static_cast<std::uint64_t>(info.head_dim)});
            expect_float_tensor(store, L + "self_attn.k_norm.weight", {static_cast<std::uint64_t>(info.head_dim)});
            expect_float_tensor(store, L + "self_attn.indexer.q_layernorm.weight", {static_cast<std::uint64_t>(info.indexer_head_dim)});
            expect_float_tensor(store, L + "self_attn.indexer.k_layernorm.weight", {static_cast<std::uint64_t>(info.indexer_head_dim)});
            if (!store.contains(L + "self_attn.indexer.index_qk_proj.weight") &&
                !store.contains(L + "self_attn.indexer.index_qk_proj.trellis")) {
                throw std::runtime_error("missing QSA indexer projection: " + L + "self_attn.indexer.index_qk_proj");
            }
        }
        // Routed experts: EXL3 per-expert projections (sampled), or stacked BF16.
        if (exl3) {
            if (layer == 0 || layer == 3) {
                for (int e = 0; e < 2; ++e) {
                    const std::string E = L + "mlp.experts." + std::to_string(e) + ".";
                    validate_exl3_projection(store, E + "gate_proj", H_i, moe);
                    validate_exl3_projection(store, E + "up_proj", H_i, moe);
                    validate_exl3_projection(store, E + "down_proj", moe, H_i);
                }
            }
        } else {
            expect_tensor(store, L + "mlp.experts.gate_up_proj", safetensors::DType::BF16,
                          {static_cast<std::uint64_t>(info.num_experts), static_cast<std::uint64_t>(2 * moe), H});
            expect_tensor(store, L + "mlp.experts.down_proj", safetensors::DType::BF16,
                          {static_cast<std::uint64_t>(info.num_experts), H, static_cast<std::uint64_t>(moe)});
        }
    }
    if (store.contains("model.language_model.layers.40.input_layernorm.weight")) {
        throw std::runtime_error("Qwen4-35B-A3B checkpoint unexpectedly contains a layer 40 tensor");
    }
}

void validate_qwen36_35b_a3b(const CheckpointStore& store, Qwen38CheckpointInfo& info) {
    const auto format = detect_qwen36_weight_format(store);
    info.weight_format = format;
    info.exl3_h128_aligned = is_qwen36_exl3_h128_aligned(info);
    info.tp2_compatible = is_qwen36_tp2_compatible(info);

    const auto H = static_cast<std::uint64_t>(info.hidden_size);
    const auto V = static_cast<std::uint64_t>(info.vocab_size);
    if (format == Qwen38WeightFormat::Bf16) {
        expect_tensor(store, "model.language_model.embed_tokens.weight", safetensors::DType::BF16, {V, H});
        expect_tensor(store, "model.language_model.norm.weight", safetensors::DType::BF16, {H});
        expect_bf16_linear(store, "lm_head", info.hidden_size, info.vocab_size);
    } else {
        expect_float_tensor(store, "model.language_model.embed_tokens.weight", {V, H});
        expect_float_tensor(store, "model.language_model.norm.weight", {H});
        expect_exl3_linear(store, "lm_head", info.hidden_size, info.vocab_size);
    }

    for (int layer = 0; layer < info.num_hidden_layers; ++layer) {
        validate_qwen36_layer_tensors(
            store, layer, info.layer_kinds[static_cast<std::size_t>(layer)], format, info, false);
    }

    if (store.contains("model.language_model.layers.40.input_layernorm.weight") ||
        store.contains("model.language_model.layers.1.ple.key_proj.weight") ||
        store.contains("model.language_model.hyper_connection_mixer.hc_norm.weight")) {
        throw std::runtime_error("Qwen3.6-35B-A3B checkpoint contains unexpected extra-layer or Flash-Next tensors");
    }
}

void parse_and_validate_config(const std::filesystem::path& config_path,
                               Qwen38CheckpointInspection& report) {
    const auto config = read_json_file(config_path, "config.json");
    const auto& top = object(config, "root");
    const auto model_type = string_value(required(top, "model_type"), "model_type");
    const auto& architectures = array(required(top, "architectures"), "architectures");
    if (architectures.size() != 1) throw std::runtime_error("unsupported config.json architecture list");
    const auto architecture = string_value(architectures.front(), "architectures[]");

    report.info.model_type = model_type;
    report.info.architecture = architecture;

    if (model_type == "qwen3_5" && architecture == "Qwen3_5ForConditionalGeneration") {
        report.family_detected = true;
        report.info.family = Qwen38ModelFamily::Qwen38_27B;
    } else if (model_type == "qwen4_exp" && architecture == "Qwen4ExpForConditionalGeneration") {
        report.family_detected = true;
        report.info.family = Qwen38ModelFamily::Qwen38FlashNext;
    } else if (model_type == "qwen3_5_moe" && architecture == "Qwen3_5MoeForConditionalGeneration") {
        report.family_detected = true;
        report.info.family = Qwen38ModelFamily::Qwen36_35B_A3B;
    } else if (model_type == "qwen4_moe" && architecture == "Qwen4MoeForConditionalGeneration") {
        report.family_detected = true;
        report.info.family = Qwen38ModelFamily::Qwen4_35B_A3B;
    } else {
        report.status = Qwen38CheckpointStatus::UnsupportedModel;
        throw std::runtime_error("unsupported checkpoint model_type/architecture: " +
                                 model_type + " / " + architecture);
    }

    const auto& text = object(required(top, "text_config"), "text_config");
    report.info.hidden_size = int_value(text, "hidden_size");
    report.info.vocab_size = int_value(text, "vocab_size");
    report.info.num_hidden_layers = int_value(text, "num_hidden_layers");
    report.info.num_attention_heads = int_value(text, "num_attention_heads");
    report.info.num_key_value_heads = int_value(text, "num_key_value_heads");
    report.info.head_dim = int_value(text, "head_dim");
    report.info.linear_num_key_heads = int_value(text, "linear_num_key_heads");
    report.info.linear_key_head_dim = int_value(text, "linear_key_head_dim");
    report.info.linear_num_value_heads = int_value(text, "linear_num_value_heads");
    report.info.linear_value_head_dim = int_value(text, "linear_value_head_dim");
    report.info.linear_conv_kernel_dim = int_value(text, "linear_conv_kernel_dim");
    report.info.full_attention_interval = int_value(text, "full_attention_interval");
    report.info.rms_norm_eps = float_value(text, "rms_norm_eps");
    {
        const JsonValue::Object* rope_params = nullptr;
        if (const auto it = text.find("rope_parameters"); it != text.end()) {
            rope_params = &object(it->second, "text_config.rope_parameters");
        }
        if (const auto v = optional_positive_double(text, "partial_rotary_factor")) {
            report.info.partial_rotary_factor = *v;
        } else if (rope_params != nullptr) {
            if (const auto rv = optional_positive_double(*rope_params, "partial_rotary_factor")) {
                report.info.partial_rotary_factor = *rv;
            }
        }
        if (report.info.partial_rotary_factor <= 0.0 || report.info.partial_rotary_factor > 1.0) {
            throw std::runtime_error("config.json partial_rotary_factor must be in (0, 1]");
        }
        if (rope_params != nullptr) {
            if (const auto rv = optional_positive_double(*rope_params, "rope_theta")) {
                report.info.rope_theta = *rv;
            }
        }
        if (const auto v = optional_positive_double(text, "rope_theta")) {
            if (rope_params == nullptr || rope_params->find("rope_theta") == rope_params->end()) {
                report.info.rope_theta = *v;
            }
        }
    }
    validate_layer_pattern(text, report.info);

    if (report.info.family == Qwen38ModelFamily::Qwen38_27B) {
        report.info.intermediate_size = int_value(text, "intermediate_size");
        if (string_value(required(text, "model_type"), "text_config.model_type") != "qwen3_5_text" ||
            report.info.hidden_size != 5120 || report.info.intermediate_size != 17408 ||
            report.info.vocab_size != 248320 || report.info.num_hidden_layers != 64 ||
            report.info.num_attention_heads != 24 || report.info.num_key_value_heads != 4 ||
            report.info.head_dim != 256 || report.info.linear_num_key_heads != 16 ||
            report.info.linear_key_head_dim != 128 || report.info.linear_num_value_heads != 48 ||
            report.info.linear_value_head_dim != 128 || report.info.linear_conv_kernel_dim != 4 ||
            report.info.full_attention_interval != 4 || report.info.rms_norm_eps != 1e-6f ||
            bool_value(top, "tie_word_embeddings")) {
            throw std::runtime_error("Qwen3.8-27B config does not match the supported text architecture");
        }
    } else if (report.info.family == Qwen38ModelFamily::Qwen38FlashNext) {
        report.info.intermediate_size = int_value(text, "moe_intermediate_size");
        if (string_value(required(text, "model_type"), "text_config.model_type") != "qwen4_exp_text" ||
            report.info.hidden_size != 2560 || report.info.intermediate_size != 640 ||
            report.info.vocab_size != 248320 || report.info.num_hidden_layers != 48 ||
            report.info.num_attention_heads != 24 || report.info.num_key_value_heads != 2 ||
            report.info.head_dim != 256 || report.info.linear_num_key_heads != 16 ||
            report.info.linear_key_head_dim != 128 || report.info.linear_num_value_heads != 48 ||
            report.info.linear_value_head_dim != 128 || report.info.linear_conv_kernel_dim != 4 ||
            report.info.full_attention_interval != 4 || report.info.rms_norm_eps != 1e-6f) {
            throw std::runtime_error("Qwen3.8-Flash-Next config does not match the supported text architecture");
        }
    } else if (report.info.family == Qwen38ModelFamily::Qwen4_35B_A3B) {
        // handled by the dedicated block below
    } else {
        if (const auto it = text.find("model_type"); it != text.end()) {
            if (string_value(it->second, "text_config.model_type") != "qwen3_5_moe_text") {
                throw std::runtime_error("Qwen3.6-35B-A3B text_config.model_type must be qwen3_5_moe_text");
            }
        }
        report.info.num_experts = int_value(text, "num_experts");
        report.info.num_experts_per_tok = int_value(text, "num_experts_per_tok");
        report.info.moe_intermediate_size = int_value(text, "moe_intermediate_size");
        report.info.shared_expert_intermediate_size = int_value(text, "shared_expert_intermediate_size");
        report.info.intermediate_size = report.info.moe_intermediate_size;
        report.info.has_shared_expert = true;

        if (report.info.hidden_size != 2048 || report.info.vocab_size != 248320 ||
            report.info.num_hidden_layers != 40 || report.info.num_attention_heads != 16 ||
            report.info.num_key_value_heads != 2 || report.info.head_dim != 256 ||
            report.info.linear_num_key_heads != 16 || report.info.linear_key_head_dim != 128 ||
            report.info.linear_num_value_heads != 32 || report.info.linear_value_head_dim != 128 ||
            report.info.linear_conv_kernel_dim != 4 || report.info.full_attention_interval != 4 ||
            report.info.rms_norm_eps != 1e-6f || report.info.num_experts != 256 ||
            report.info.num_experts_per_tok != 8 || report.info.moe_intermediate_size != 512 ||
            report.info.shared_expert_intermediate_size != 512 ||
            optional_bool_value(top, text, "tie_word_embeddings")) {
            throw std::runtime_error("Qwen3.6-35B-A3B config does not match the supported text architecture");
        }
        report.info.exl3_h128_aligned = is_qwen36_exl3_h128_aligned(report.info);
        report.info.tp2_compatible = is_qwen36_tp2_compatible(report.info);
    }

    if (report.info.family == Qwen38ModelFamily::Qwen4_35B_A3B) {
        report.info.num_experts = int_value(text, "num_experts");
        report.info.num_experts_per_tok = int_value(text, "num_experts_per_tok");
        report.info.moe_intermediate_size = int_value(text, "moe_intermediate_size");
        report.info.shared_expert_intermediate_size = int_value(text, "shared_expert_intermediate_size");
        report.info.intermediate_size = report.info.moe_intermediate_size;
        report.info.has_shared_expert = true;
        if (string_value(required(text, "model_type"), "text_config.model_type") != "qwen4_moe_text" ||
            report.info.hidden_size != 2048 || report.info.vocab_size != 248320 ||
            report.info.num_hidden_layers != 40 || report.info.num_attention_heads != 16 ||
            report.info.num_key_value_heads != 2 || report.info.head_dim != 256 ||
            report.info.linear_num_key_heads != 16 || report.info.linear_key_head_dim != 128 ||
            report.info.linear_num_value_heads != 32 || report.info.linear_value_head_dim != 128 ||
            report.info.linear_conv_kernel_dim != 4 || report.info.full_attention_interval != 4 ||
            report.info.rms_norm_eps != 1e-6f || report.info.num_experts != 256 ||
            report.info.num_experts_per_tok != 8 || report.info.moe_intermediate_size != 512 ||
            report.info.shared_expert_intermediate_size != 512 ||
            optional_bool_value(top, text, "tie_word_embeddings")) {
            throw std::runtime_error("Qwen4-35B-A3B config does not match the supported qwen4_moe text architecture");
        }
        report.info.has_hyper_connections = int_value(text, "hc_count") == 4;
        report.info.hc_count = int_value(text, "hc_count");
        report.info.hc_lowrank = int_value(text, "hc_lowrank");
        report.info.max_position_embeddings = int_value(text, "max_position_embeddings");
        report.info.mtp_num_hidden_layers = int_value(text, "mtp_num_hidden_layers");
        report.info.indexer_n_heads = int_value(text, "indexer_n_heads");
        report.info.indexer_head_dim = int_value(text, "indexer_head_dim");
        report.info.indexer_kv_heads = int_value(text, "indexer_kv_heads");
        report.info.indexer_compress_ratio = int_value(text, "indexer_compress_ratio");
        report.info.indexer_budget = int_value(text, "indexer_budget");
        report.info.ngram_size = int_value(text, "ngram_size");
        report.info.has_ple = text.find("ple_layer_ids") != text.end();
        if (report.info.hc_count != 4 || report.info.hc_lowrank != 256 ||
            report.info.max_position_embeddings != 1048576 || report.info.mtp_num_hidden_layers != 1 ||
            report.info.indexer_n_heads != 4 || report.info.indexer_head_dim != 128 ||
            report.info.indexer_kv_heads != 1 || report.info.indexer_compress_ratio != 4 ||
            report.info.indexer_budget != 2048 || report.info.ngram_size != 3 ||
            !report.info.has_ple) {
            throw std::runtime_error("Qwen4-35B-A3B qwen4_moe_text HC/PLE/indexer fields do not match the supported architecture");
        }
        report.info.ple_layer_ids.clear();
        for (const auto& pid : array(required(text, "ple_layer_ids"), "text_config.ple_layer_ids")) {
            report.info.ple_layer_ids.push_back(int_value_of(pid));
        }
        if (report.info.ple_layer_ids != std::vector<int>{2}) {
            throw std::runtime_error("Qwen4-35B-A3B ple_layer_ids must be [2] (0-based layer 1)");
        }
        const int rotary_dim = static_cast<int>(
            static_cast<double>(report.info.head_dim) * report.info.partial_rotary_factor);
        if (rotary_dim <= 0 || rotary_dim > report.info.head_dim || (rotary_dim % 2) != 0) {
            throw std::runtime_error("Qwen4-35B-A3B rotary_dim derived from partial_rotary_factor must be positive, even, and <= head_dim");
        }
        report.info.exl3_h128_aligned = is_qwen36_exl3_h128_aligned(report.info);
        report.info.tp2_compatible = is_qwen36_tp2_compatible(report.info);
    }
}

void detect_qwen36_from_index_and_headers(const std::filesystem::path& root,
                                          const std::map<std::string, std::string>& weight_map,
                                          const std::vector<std::string>& present_shards,
                                          Qwen38CheckpointInspection& report) {
    if (weight_map.find("lm_head.weight") == weight_map.end() &&
        weight_map.find("lm_head.trellis") == weight_map.end()) {
        return;
    }
    if (weight_map.find("model.language_model.embed_tokens.weight") == weight_map.end() ||
        weight_map.find("model.language_model.norm.weight") == weight_map.end()) {
        return;
    }
    for (const auto& [name, _] : weight_map) {
        if (name.find(".ple.") != std::string::npos ||
            name.find("hyper_connection_mixer") != std::string::npos) {
            return;
        }
    }

    constexpr int kExpectedLayers = 40;
    std::array<bool, kExpectedLayers> seen_gdn{};
    std::array<bool, kExpectedLayers> seen_attn{};
    std::array<bool, kExpectedLayers> seen_moe{};
    std::set<int> layer_indices;

    const std::string layer_prefix = "model.language_model.layers.";
    for (const auto& [name, _] : weight_map) {
        if (name.rfind(layer_prefix, 0) != 0) continue;
        const std::size_t dot = name.find('.', layer_prefix.size());
        if (dot == std::string::npos) continue;
        int layer_idx = -1;
        try {
            layer_idx = std::stoi(name.substr(layer_prefix.size(), dot - layer_prefix.size()));
        } catch (...) {
            continue;
        }
        layer_indices.insert(layer_idx);
        if (layer_idx < 0 || layer_idx >= kExpectedLayers) return;
        const std::string_view suffix(name.data() + dot + 1, name.size() - dot - 1);
        if (suffix.rfind("linear_attn.", 0) == 0) seen_gdn[static_cast<std::size_t>(layer_idx)] = true;
        if (suffix.rfind("self_attn.", 0) == 0) seen_attn[static_cast<std::size_t>(layer_idx)] = true;
        if (suffix.rfind("mlp.experts.", 0) == 0) seen_moe[static_cast<std::size_t>(layer_idx)] = true;
    }

    if (static_cast<int>(layer_indices.size()) != kExpectedLayers) return;
    for (int i = 0; i < kExpectedLayers; ++i) {
        if (!seen_moe[static_cast<std::size_t>(i)]) return;
        const bool expected_full = (i % 4) == 3;
        if (expected_full) {
            if (!seen_attn[static_cast<std::size_t>(i)] || seen_gdn[static_cast<std::size_t>(i)]) return;
        } else {
            if (!seen_gdn[static_cast<std::size_t>(i)] || seen_attn[static_cast<std::size_t>(i)]) return;
        }
    }

    if (present_shards.empty()) return;
    const CheckpointStore present_store(root, present_shards);

    const bool has_bf16_sig =
        weight_map.count("lm_head.weight") > 0 &&
        (weight_map.count("model.language_model.layers.0.mlp.experts.gate_up_proj") > 0 ||
         weight_map.count("model.language_model.layers.1.mlp.experts.gate_up_proj") > 0);
    const bool has_exl3_sig =
        weight_map.count("lm_head.trellis") > 0 &&
        (weight_map.count("model.language_model.layers.0.mlp.experts.0.gate_proj.trellis") > 0 ||
         weight_map.count("model.language_model.layers.1.mlp.experts.0.gate_proj.trellis") > 0);
    if (has_bf16_sig == has_exl3_sig) return;

    const auto format = has_bf16_sig ? Qwen38WeightFormat::Bf16 : Qwen38WeightFormat::Exl3;

    // Verify observed shapes from actually present shards without fabricating missing ones.
    if (present_store.contains("model.language_model.norm.weight")) {
        const auto& norm_info = present_store.info("model.language_model.norm.weight");
        if (norm_info.shape != std::vector<std::uint64_t>{2048}) return;
        report.info.hidden_size = 2048;
    }
    if (format == Qwen38WeightFormat::Bf16 && present_store.contains("lm_head.weight")) {
        const auto& lm_info = present_store.info("lm_head.weight");
        if (lm_info.dtype != safetensors::DType::BF16 ||
            lm_info.shape != std::vector<std::uint64_t>{248320, 2048}) {
            return;
        }
        report.info.vocab_size = 248320;
        report.info.hidden_size = 2048;
    } else if (format == Qwen38WeightFormat::Exl3 && present_store.contains("lm_head.trellis")) {
        const auto& lm_info = present_store.info("lm_head.trellis");
        if (lm_info.dtype != safetensors::DType::I16 || lm_info.shape.size() != 3 ||
            lm_info.shape[0] != 2048 / 16 || lm_info.shape[1] != 248320 / 16) {
            return;
        }
        report.info.vocab_size = 248320;
        report.info.hidden_size = 2048;
    }

    if (report.info.hidden_size == 0) {
        for (int i = 0; i < kExpectedLayers; ++i) {
            const std::string norm_key = layer_prefix + std::to_string(i) + ".input_layernorm.weight";
            if (present_store.contains(norm_key)) {
                const auto& t = present_store.info(norm_key);
                if (t.shape == std::vector<std::uint64_t>{2048}) {
                    report.info.hidden_size = 2048;
                    break;
                }
                return;
            }
        }
    }
    if (report.info.hidden_size != 2048) return;

    report.family_detected = true;
    report.info.family = Qwen38ModelFamily::Qwen36_35B_A3B;
    report.info.model_type = "qwen3_5_moe";
    report.info.architecture = "Qwen3_5MoeForConditionalGeneration";
    report.info.weight_format = format;
    report.info.num_hidden_layers = kExpectedLayers;
    report.info.full_attention_interval = 4;
    report.info.layer_kinds.clear();
    report.info.layer_kinds.reserve(kExpectedLayers);
    for (int i = 0; i < kExpectedLayers; ++i) {
        report.info.layer_kinds.push_back((i % 4 == 3) ? Qwen38CheckpointLayerKind::FullAttention
                                                       : Qwen38CheckpointLayerKind::Gdn);
    }

    // Observe remaining Qwen3.6-35B-A3B dimensions from present shard headers only.
    for (int i = 0; i < kExpectedLayers; ++i) {
        const std::string p = layer_prefix + std::to_string(i) + ".";
        if (i % 4 != 3 && present_store.contains(p + "linear_attn.conv1d.weight") &&
            present_store.contains(p + "linear_attn.A_log") &&
            present_store.contains(p + "linear_attn.norm.weight")) {
            const auto& conv = present_store.info(p + "linear_attn.conv1d.weight");
            const auto& alog = present_store.info(p + "linear_attn.A_log");
            const auto& gnorm = present_store.info(p + "linear_attn.norm.weight");
            if (conv.shape == std::vector<std::uint64_t>{8192, 1, 4} &&
                alog.shape == std::vector<std::uint64_t>{32} &&
                gnorm.shape == std::vector<std::uint64_t>{128}) {
                report.info.linear_num_key_heads = 16;
                report.info.linear_key_head_dim = 128;
                report.info.linear_num_value_heads = 32;
                report.info.linear_value_head_dim = 128;
                report.info.linear_conv_kernel_dim = 4;
            }
        }
        if (i % 4 == 3 && present_store.contains(p + "self_attn.q_norm.weight")) {
            const auto& qn = present_store.info(p + "self_attn.q_norm.weight");
            bool attn_ok = (qn.shape == std::vector<std::uint64_t>{256});
            if (format == Qwen38WeightFormat::Bf16) {
                attn_ok = attn_ok &&
                    (!present_store.contains(p + "self_attn.q_proj.weight") ||
                     present_store.info(p + "self_attn.q_proj.weight").shape == std::vector<std::uint64_t>{8192, 2048}) &&
                    (!present_store.contains(p + "self_attn.k_proj.weight") ||
                     present_store.info(p + "self_attn.k_proj.weight").shape == std::vector<std::uint64_t>{512, 2048});
            } else {
                attn_ok = attn_ok &&
                    (!present_store.contains(p + "self_attn.q_proj.trellis") ||
                     (present_store.info(p + "self_attn.q_proj.trellis").shape.size() == 3 &&
                      present_store.info(p + "self_attn.q_proj.trellis").shape[0] == 2048 / 16 &&
                      present_store.info(p + "self_attn.q_proj.trellis").shape[1] == 8192 / 16)) &&
                    (!present_store.contains(p + "self_attn.k_proj.trellis") ||
                     (present_store.info(p + "self_attn.k_proj.trellis").shape.size() == 3 &&
                      present_store.info(p + "self_attn.k_proj.trellis").shape[0] == 2048 / 16 &&
                      present_store.info(p + "self_attn.k_proj.trellis").shape[1] == 512 / 16));
            }
            if (attn_ok) {
                report.info.num_attention_heads = 16;
                report.info.num_key_value_heads = 2;
                report.info.head_dim = 256;
            }
        }
        if (present_store.contains(p + "mlp.gate.weight") &&
            present_store.contains(p + "mlp.shared_expert_gate.weight")) {
            const auto& gate = present_store.info(p + "mlp.gate.weight");
            bool moe_ok = (gate.shape == std::vector<std::uint64_t>{256, 2048});
            if (format == Qwen38WeightFormat::Bf16) {
                moe_ok = moe_ok &&
                    (!present_store.contains(p + "mlp.shared_expert.gate_proj.weight") ||
                     present_store.info(p + "mlp.shared_expert.gate_proj.weight").shape == std::vector<std::uint64_t>{512, 2048});
            } else {
                moe_ok = moe_ok &&
                    (!present_store.contains(p + "mlp.shared_expert.gate_proj.trellis") ||
                     (present_store.info(p + "mlp.shared_expert.gate_proj.trellis").shape.size() == 3 &&
                      present_store.info(p + "mlp.shared_expert.gate_proj.trellis").shape[0] == 2048 / 16 &&
                      present_store.info(p + "mlp.shared_expert.gate_proj.trellis").shape[1] == 512 / 16));
            }
            if (moe_ok) {
                report.info.num_experts = 256;
                report.info.moe_intermediate_size = 512;
                report.info.shared_expert_intermediate_size = 512;
                report.info.intermediate_size = 512;
                report.info.has_shared_expert = true;
            }
        }
    }

    if (report.info.num_attention_heads == 16 && report.info.linear_num_value_heads == 32 &&
        report.info.num_experts == 256 && report.info.vocab_size == 248320) {
        report.info.exl3_h128_aligned = is_qwen36_exl3_h128_aligned(report.info);
        report.info.tp2_compatible = is_qwen36_tp2_compatible(report.info);

        try {
            for (int i = 0; i < kExpectedLayers; ++i) {
                validate_qwen36_layer_tensors(
                    present_store, i, report.info.layer_kinds[static_cast<std::size_t>(i)],
                    format, report.info, true);
            }
        } catch (const std::exception& err) {
            report.validation_errors.push_back(err.what());
        }
    }
}

void inspect_partial_qwen36_shards(const std::filesystem::path& root,
                                   const std::map<std::string, std::string>& weight_map,
                                   const std::vector<std::string>& present_shards,
                                   Qwen38CheckpointInspection& report) {
    const bool has_bf16_lm_head = weight_map.count("lm_head.weight") > 0;
    const bool has_exl3_lm_head = weight_map.count("lm_head.trellis") > 0;
    bool has_bf16_experts = false;
    bool has_exl3_experts = false;
    for (int i = 0; i < report.info.num_hidden_layers; ++i) {
        const std::string p = "model.language_model.layers." + std::to_string(i) + ".";
        if (weight_map.count(p + "mlp.experts.gate_up_proj") > 0 ||
            weight_map.count(p + "mlp.experts.down_proj") > 0) {
            has_bf16_experts = true;
        }
        if (weight_map.count(p + "mlp.experts.0.gate_proj.trellis") > 0 ||
            weight_map.count(p + "mlp.shared_expert.gate_proj.trellis") > 0) {
            has_exl3_experts = true;
        }
    }

    if ((has_bf16_lm_head || has_bf16_experts) && (has_exl3_lm_head || has_exl3_experts)) {
        report.status = Qwen38CheckpointStatus::InvalidSchema;
        report.validation_errors.push_back(
            "Qwen3.6-35B-A3B checkpoint mixes BF16 and EXL3 tensor schemas");
        return;
    }
    if (has_bf16_lm_head && has_bf16_experts) {
        report.info.weight_format = Qwen38WeightFormat::Bf16;
    } else if (has_exl3_lm_head && has_exl3_experts) {
        report.info.weight_format = Qwen38WeightFormat::Exl3;
    } else {
        return;
    }

    if (present_shards.empty()) return;

    try {
        const CheckpointStore present_store(root, present_shards);
        const auto H = static_cast<std::uint64_t>(report.info.hidden_size);
        const auto V = static_cast<std::uint64_t>(report.info.vocab_size);
        if (report.info.weight_format == Qwen38WeightFormat::Bf16) {
            if (present_store.contains("model.language_model.embed_tokens.weight")) {
                expect_tensor(present_store, "model.language_model.embed_tokens.weight",
                              safetensors::DType::BF16, {V, H});
            }
            if (present_store.contains("model.language_model.norm.weight")) {
                expect_tensor(present_store, "model.language_model.norm.weight",
                              safetensors::DType::BF16, {H});
            }
            if (present_store.contains("lm_head.weight") ||
                present_store.contains("lm_head.trellis")) {
                expect_bf16_linear(present_store, "lm_head",
                                   report.info.hidden_size, report.info.vocab_size);
            }
        } else {
            if (present_store.contains("model.language_model.embed_tokens.weight")) {
                expect_float_tensor(present_store, "model.language_model.embed_tokens.weight",
                                    {V, H});
            }
            if (present_store.contains("model.language_model.norm.weight")) {
                expect_float_tensor(present_store, "model.language_model.norm.weight", {H});
            }
            if (present_store.contains("lm_head.trellis") ||
                present_store.contains("lm_head.weight")) {
                expect_exl3_linear(present_store, "lm_head",
                                   report.info.hidden_size, report.info.vocab_size);
            }
        }

        for (int i = 0; i < report.info.num_hidden_layers; ++i) {
            validate_qwen36_layer_tensors(
                present_store, i, report.info.layer_kinds[static_cast<std::size_t>(i)],
                report.info.weight_format, report.info, true);
        }

        if (present_store.contains("model.language_model.layers.40.input_layernorm.weight") ||
            present_store.contains("model.language_model.layers.1.ple.key_proj.weight") ||
            present_store.contains("model.language_model.hyper_connection_mixer.hc_norm.weight")) {
            throw std::runtime_error(
                "Qwen3.6-35B-A3B checkpoint contains unexpected extra-layer or Flash-Next tensors");
        }
    } catch (const std::exception& err) {
        report.status = Qwen38CheckpointStatus::InvalidSchema;
        report.validation_errors.push_back(err.what());
    }
}

std::string join_errors(const std::vector<std::string>& items) {
    std::ostringstream oss;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i != 0) oss << "; ";
        oss << items[i];
    }
    return oss.str();
}

}  // namespace

Qwen38CheckpointInspection probe_qwen38_checkpoint(const std::filesystem::path& checkpoint_dir) {
    Qwen38CheckpointInspection report;
    report.resolved_dir = resolve_checkpoint_candidate(checkpoint_dir);

    if (!std::filesystem::exists(report.resolved_dir) ||
        !std::filesystem::is_directory(report.resolved_dir)) {
        report.status = Qwen38CheckpointStatus::Incomplete;
        report.missing_files = {"config.json", "model.safetensors.index.json"};
        report.validation_errors.push_back("checkpoint directory does not exist: " +
                                           report.resolved_dir.string());
        return report;
    }

    const auto config_path = report.resolved_dir / "config.json";
    const auto index_path = report.resolved_dir / "model.safetensors.index.json";
    const bool has_config = std::filesystem::exists(config_path);
    const bool has_index = std::filesystem::exists(index_path);

    if (!has_config) report.missing_files.push_back("config.json");
    if (!has_index) report.missing_files.push_back("model.safetensors.index.json");

    std::map<std::string, std::string> weight_map;
    std::vector<std::string> present_shards;
    bool index_valid = false;
    if (has_index) {
        try {
            weight_map = parse_weight_map(index_path);
            report.indexed_tensor_count = weight_map.size();
            std::set<std::string> unique_shards;
            for (const auto& [_, shard_rel] : weight_map) {
                unique_shards.insert(shard_rel);
            }
            report.expected_shard_count = unique_shards.size();
            for (const auto& shard_rel : unique_shards) {
                if (std::filesystem::exists(report.resolved_dir / shard_rel)) {
                    ++report.present_shard_count;
                    present_shards.push_back(shard_rel);
                } else {
                    report.missing_files.push_back(shard_rel);
                }
            }
            index_valid = true;
        } catch (const std::exception& err) {
            report.status = Qwen38CheckpointStatus::InvalidSchema;
            report.validation_errors.push_back(err.what());
        }
    }

    std::sort(report.missing_files.begin(), report.missing_files.end());
    report.missing_files.erase(std::unique(report.missing_files.begin(), report.missing_files.end()),
                               report.missing_files.end());

    bool config_valid = false;
    if (has_config) {
        try {
            parse_and_validate_config(config_path, report);
            config_valid = true;
        } catch (const std::exception& err) {
            if (report.status != Qwen38CheckpointStatus::UnsupportedModel || report.family_detected) {
                report.status = Qwen38CheckpointStatus::InvalidSchema;
            }
            report.validation_errors.push_back(err.what());
        }
        if (config_valid && index_valid && !report.missing_files.empty() &&
            report.info.family == Qwen38ModelFamily::Qwen36_35B_A3B) {
            inspect_partial_qwen36_shards(report.resolved_dir, weight_map, present_shards, report);
        }
    } else if (index_valid) {
        try {
            detect_qwen36_from_index_and_headers(report.resolved_dir, weight_map, present_shards, report);
        } catch (const std::exception& err) {
            report.validation_errors.push_back(err.what());
        }
    }

    if (!report.missing_files.empty()) {
        if (has_config && report.status == Qwen38CheckpointStatus::InvalidSchema) {
            return report;
        }
        if (has_config && !config_valid && report.status == Qwen38CheckpointStatus::UnsupportedModel) {
            return report;
        }
        report.status = Qwen38CheckpointStatus::Incomplete;
        report.schema_valid = false;
        report.loadable = false;
        report.ready_for_inference = false;
        report.validation_errors.push_back("missing required checkpoint files: " +
                                           join_errors(report.missing_files));
        return report;
    }

    if (!config_valid || !index_valid) {
        if (report.status != Qwen38CheckpointStatus::UnsupportedModel) {
            report.status = Qwen38CheckpointStatus::InvalidSchema;
        }
        return report;
    }

    try {
        const CheckpointStore store(report.resolved_dir);
        if (report.info.family == Qwen38ModelFamily::Qwen38_27B) {
            validate_dense_27b(store, report.info);
        } else if (report.info.family == Qwen38ModelFamily::Qwen38FlashNext) {
            validate_flash_next(store, report.info);
        } else if (report.info.family == Qwen38ModelFamily::Qwen4_35B_A3B) {
            validate_qwen4_35b_a3b(store, report.info);
        } else {
            validate_qwen36_35b_a3b(store, report.info);
        }
    } catch (const std::exception& err) {
        report.status = Qwen38CheckpointStatus::InvalidSchema;
        report.schema_valid = false;
        report.loadable = false;
        report.ready_for_inference = false;
        report.validation_errors.push_back(err.what());
        return report;
    }

    report.status = Qwen38CheckpointStatus::Ready;
    report.schema_valid = true;
    report.loadable = true;
    report.ready_for_inference = (report.info.family != Qwen38ModelFamily::Qwen36_35B_A3B &&
                                  report.info.family != Qwen38ModelFamily::Qwen4_35B_A3B);
    return report;
}

Qwen38CheckpointInfo inspect_qwen38_checkpoint(const std::filesystem::path& checkpoint_dir) {
    const auto report = probe_qwen38_checkpoint(checkpoint_dir);
    if (report.status == Qwen38CheckpointStatus::Ready) {
        return report.info;
    }
    if (report.status == Qwen38CheckpointStatus::Incomplete) {
        throw std::runtime_error("incomplete checkpoint at " + report.resolved_dir.string() +
                                 "; missing files: " + join_errors(report.missing_files));
    }
    if (!report.validation_errors.empty()) {
        throw std::runtime_error(report.validation_errors.front());
    }
    throw std::runtime_error("checkpoint inspection failed: " + checkpoint_dir.string());
}

}  // namespace homeengine::runtime
