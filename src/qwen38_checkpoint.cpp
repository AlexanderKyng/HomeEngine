#include "homeengine/qwen38_checkpoint.hpp"

#include "homeengine/homequant_checkpoint.hpp"
#include "homeengine/model_loader.hpp"
#include "homeengine/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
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
    explicit JsonParser(std::string_view input) : input_(input) {}

    JsonValue parse() {
        skip_space();
        auto result = parse_value();
        skip_space();
        if (position_ != input_.size()) fail("trailing data");
        return result;
    }

private:
    [[noreturn]] void fail(const char* message) const {
        throw std::runtime_error("invalid config.json at byte " + std::to_string(position_) + ": " + message);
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

std::filesystem::path resolve_checkpoint_dir(const std::filesystem::path& path) {
    if (std::filesystem::exists(path / "config.json") &&
        std::filesystem::exists(path / "model.safetensors.index.json")) return path;
    const auto nested = path / "checkpoint";
    if (std::filesystem::exists(nested / "config.json") &&
        std::filesystem::exists(nested / "model.safetensors.index.json")) return nested;
    throw std::runtime_error("checkpoint needs config.json and model.safetensors.index.json: " + path.string());
}

std::filesystem::path resolve_homequant_dir(const std::filesystem::path& path) {
    if (std::filesystem::exists(path / "config.json") &&
        std::filesystem::exists(path / "manifest.json")) return path;
    const auto nested = path / "checkpoint";
    if (std::filesystem::exists(nested / "config.json") &&
        std::filesystem::exists(nested / "manifest.json")) return nested;
    throw std::runtime_error("HomeQuant checkpoint needs config.json and manifest.json: " + path.string());
}

JsonValue read_config(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open checkpoint config: " + path.string());
    const std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return JsonParser(contents).parse();
}

void validate_layer_pattern(const JsonValue::Object& text, Qwen38CheckpointInfo& result) {
    const auto& kinds = array(required(text, "layer_types"), "text_config.layer_types");
    if (static_cast<int>(kinds.size()) != result.num_hidden_layers) {
        throw std::runtime_error("config.json layer_types length does not match num_hidden_layers");
    }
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

void validate_dense_27b(const CheckpointStore& store, const Qwen38CheckpointInfo& info) {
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
}

void validate_flash_next(const CheckpointStore& store, const Qwen38CheckpointInfo& info) {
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
}

void validate_homequant(const HomeQuantCheckpointStore& store, const Qwen38CheckpointInfo& info) {
    if (info.family != Qwen38ModelFamily::Qwen38_27B)
        throw std::runtime_error("HomeQuant W6A8 supports only Qwen3.8-27B");
    const auto H = static_cast<std::uint64_t>(info.hidden_size);
    const auto I = static_cast<std::uint64_t>(info.intermediate_size);
    const auto V = static_cast<std::uint64_t>(info.vocab_size);
    std::size_t quantized_count = 0;
    std::size_t fp32_norm_count = 0;

    const auto require_excluded = [&](const std::string& key,
                                      safetensors::DType dtype,
                                      std::initializer_list<std::uint64_t> shape) {
        const auto& entry = store.info(key);
        if (entry.kind != HomeQuantTensorKind::ExcludedTensor || entry.dtype != dtype ||
            !std::equal(entry.shape.begin(), entry.shape.end(), shape.begin(), shape.end()))
            throw std::runtime_error("HomeQuant excluded tensor metadata mismatch: " + key);
    };
    const auto require_quantized = [&](const std::string& key, std::uint64_t n, std::uint64_t k) {
        const auto& entry = store.info(key);
        if (entry.kind != HomeQuantTensorKind::QuantizedLinearWeight ||
            entry.shape != std::vector<std::uint64_t>{n, k} || entry.group_size != static_cast<int>(k))
            throw std::runtime_error("HomeQuant INT6 projection metadata mismatch: " + key);
        ++quantized_count;
    };

    require_excluded("lm_head.weight", safetensors::DType::BF16, {V, H});
    require_excluded("model.language_model.embed_tokens.weight", safetensors::DType::BF16, {V, H});
    require_excluded("model.language_model.norm.weight", safetensors::DType::BF16, {H});

    for (int layer = 0; layer < info.num_hidden_layers; ++layer) {
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        for (const char* norm : {"input_layernorm.weight", "post_attention_layernorm.weight"}) {
            const auto& entry = store.info(prefix + norm);
            if (entry.kind != HomeQuantTensorKind::ExcludedTensor || entry.dtype != safetensors::DType::F32 ||
                entry.shape != std::vector<std::uint64_t>{H})
                throw std::runtime_error("HomeQuant SmoothQuant RMSNorm must be FP32: " + prefix + norm);
            ++fp32_norm_count;
        }
        require_quantized(prefix + "mlp.gate_proj.weight", I, H);
        require_quantized(prefix + "mlp.up_proj.weight", I, H);
        require_quantized(prefix + "mlp.down_proj.weight", H, I);

        if (info.layer_kinds[static_cast<std::size_t>(layer)] == Qwen38CheckpointLayerKind::Gdn) {
            require_quantized(prefix + "linear_attn.in_proj_qkv.weight", 10240, H);
            require_quantized(prefix + "linear_attn.in_proj_z.weight", 6144, H);
            require_quantized(prefix + "linear_attn.out_proj.weight", H, 6144);
            require_quantized(prefix + "linear_attn.in_proj_a.weight", 48, H);
            require_quantized(prefix + "linear_attn.in_proj_b.weight", 48, H);
            require_excluded(prefix + "linear_attn.conv1d.weight", safetensors::DType::BF16,
                             {10240, 1, static_cast<std::uint64_t>(info.linear_conv_kernel_dim)});
            require_excluded(prefix + "linear_attn.A_log", safetensors::DType::BF16, {48});
            require_excluded(prefix + "linear_attn.dt_bias", safetensors::DType::BF16, {48});
            require_excluded(prefix + "linear_attn.norm.weight", safetensors::DType::BF16, {128});
        } else {
            require_quantized(prefix + "self_attn.q_proj.weight", 12288, H);
            require_quantized(prefix + "self_attn.k_proj.weight", 1024, H);
            require_quantized(prefix + "self_attn.v_proj.weight", 1024, H);
            require_quantized(prefix + "self_attn.o_proj.weight", H, 6144);
            require_excluded(prefix + "self_attn.q_norm.weight", safetensors::DType::BF16, {256});
            require_excluded(prefix + "self_attn.k_norm.weight", safetensors::DType::BF16, {256});
        }
    }
    if (quantized_count != 496 || fp32_norm_count != 128 || store.info("lm_head.weight").kind != HomeQuantTensorKind::ExcludedTensor)
        throw std::runtime_error("HomeQuant manifest does not contain the expected 496 INT6 projections and 128 FP32 norms");
}

}  // namespace

static Qwen38CheckpointInfo inspect_qwen38_checkpoint_impl(
    const std::filesystem::path& checkpoint_dir, bool homequant) {
    const auto root = homequant ? resolve_homequant_dir(checkpoint_dir) : resolve_checkpoint_dir(checkpoint_dir);
    const auto config = read_config(root / "config.json");
    const auto& top = object(config, "root");
    const auto model_type = string_value(required(top, "model_type"), "model_type");
    const auto& architectures = array(required(top, "architectures"), "architectures");
    if (architectures.size() != 1) throw std::runtime_error("unsupported config.json architecture list");
    const auto architecture = string_value(architectures.front(), "architectures[]");
    const auto& text = object(required(top, "text_config"), "text_config");

    Qwen38CheckpointInfo result;
    result.model_type = model_type;
    result.hidden_size = int_value(text, "hidden_size");
    result.vocab_size = int_value(text, "vocab_size");
    result.num_hidden_layers = int_value(text, "num_hidden_layers");
    result.num_attention_heads = int_value(text, "num_attention_heads");
    result.num_key_value_heads = int_value(text, "num_key_value_heads");
    result.head_dim = int_value(text, "head_dim");
    result.linear_num_key_heads = int_value(text, "linear_num_key_heads");
    result.linear_key_head_dim = int_value(text, "linear_key_head_dim");
    result.linear_num_value_heads = int_value(text, "linear_num_value_heads");
    result.linear_value_head_dim = int_value(text, "linear_value_head_dim");
    result.linear_conv_kernel_dim = int_value(text, "linear_conv_kernel_dim");
    result.full_attention_interval = int_value(text, "full_attention_interval");
    result.rms_norm_eps = float_value(text, "rms_norm_eps");
    validate_layer_pattern(text, result);

    if (model_type == "qwen3_5" && architecture == "Qwen3_5ForConditionalGeneration") {
        result.family = Qwen38ModelFamily::Qwen38_27B;
        result.intermediate_size = int_value(text, "intermediate_size");
        if (string_value(required(text, "model_type"), "text_config.model_type") != "qwen3_5_text" ||
            result.hidden_size != 5120 || result.intermediate_size != 17408 || result.vocab_size != 248320 ||
            result.num_hidden_layers != 64 || result.num_attention_heads != 24 ||
            result.num_key_value_heads != 4 || result.head_dim != 256 ||
            result.linear_num_key_heads != 16 || result.linear_key_head_dim != 128 ||
            result.linear_num_value_heads != 48 || result.linear_value_head_dim != 128 ||
            result.linear_conv_kernel_dim != 4 || result.full_attention_interval != 4 ||
            result.rms_norm_eps != 1e-6f || bool_value(top, "tie_word_embeddings")) {
            throw std::runtime_error("Qwen3.8-27B config does not match the supported text architecture");
        }
    } else if (model_type == "qwen4_exp" && architecture == "Qwen4ExpForConditionalGeneration") {
        result.family = Qwen38ModelFamily::Qwen38FlashNext;
        result.intermediate_size = int_value(text, "moe_intermediate_size");
        if (string_value(required(text, "model_type"), "text_config.model_type") != "qwen4_exp_text" ||
            result.hidden_size != 2560 || result.intermediate_size != 640 || result.vocab_size != 248320 ||
            result.num_hidden_layers != 48 || result.num_attention_heads != 24 ||
            result.num_key_value_heads != 2 || result.head_dim != 256 ||
            result.linear_num_key_heads != 16 || result.linear_key_head_dim != 128 ||
            result.linear_num_value_heads != 48 || result.linear_value_head_dim != 128 ||
            result.linear_conv_kernel_dim != 4 || result.full_attention_interval != 4 ||
            result.rms_norm_eps != 1e-6f) {
            throw std::runtime_error("Qwen3.8-Flash-Next config does not match the supported text architecture");
        }
    } else {
        throw std::runtime_error("unsupported Qwen3.8 checkpoint model_type/architecture: " +
                                 model_type + " / " + architecture);
    }

    if (homequant) {
        HomeQuantCheckpointStore store(root);
        validate_homequant(store, result);
    } else {
        const CheckpointStore store(root);
        if (result.family == Qwen38ModelFamily::Qwen38_27B) validate_dense_27b(store, result);
        else validate_flash_next(store, result);
    }
    return result;
}

Qwen38CheckpointInfo inspect_qwen38_checkpoint(const std::filesystem::path& checkpoint_dir) {
    return inspect_qwen38_checkpoint_impl(checkpoint_dir, false);
}

Qwen38CheckpointInfo inspect_qwen38_homequant_checkpoint(const std::filesystem::path& checkpoint_dir) {
    return inspect_qwen38_checkpoint_impl(checkpoint_dir, true);
}

}  // namespace homeengine::runtime
