#include "homeengine/homequant_checkpoint.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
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
    std::variant<std::nullptr_t, bool, std::uint64_t, double, std::string, Array, Object> value;
};

[[noreturn]] void json_fail(std::size_t at, const char* message) {
    throw std::runtime_error("invalid HomeQuant manifest at byte " + std::to_string(at) + ": " + message);
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7f) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : text_(text) {}

    JsonValue parse() {
        skip_space();
        auto result = parse_value();
        skip_space();
        if (pos_ != text_.size()) json_fail(pos_, "trailing data");
        return result;
    }

private:
    void skip_space() {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\n' ||
               text_[pos_] == '\r' || text_[pos_] == '\t')) ++pos_;
    }

    bool consume(char c) {
        if (pos_ < text_.size() && text_[pos_] == c) { ++pos_; return true; }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) json_fail(pos_, "unexpected character");
    }

    std::uint32_t hex4() {
        if (text_.size() - pos_ < 4) json_fail(pos_, "truncated Unicode escape");
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
            else json_fail(pos_ - 1, "invalid Unicode escape");
        }
        return value;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < text_.size()) {
            const auto c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) json_fail(pos_ - 1, "control byte in string");
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (pos_ == text_.size()) json_fail(pos_, "truncated escape");
            switch (text_[pos_++]) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = hex4();
                    if (cp >= 0xd800 && cp <= 0xdbff) {
                        if (text_.size() - pos_ < 6 || text_[pos_] != '\\' || text_[pos_ + 1] != 'u')
                            json_fail(pos_, "unpaired high surrogate");
                        pos_ += 2;
                        const auto low = hex4();
                        if (low < 0xdc00 || low > 0xdfff) json_fail(pos_ - 4, "invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        json_fail(pos_ - 4, "unpaired low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: json_fail(pos_ - 1, "invalid escape");
            }
        }
        json_fail(pos_, "unterminated string");
    }

    JsonValue parse_number() {
        const auto begin = pos_;
        const bool negative = consume('-');
        if (consume('0')) {
            if (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])))
                json_fail(pos_, "leading zero");
        } else {
            if (pos_ == text_.size() || text_[pos_] < '1' || text_[pos_] > '9') json_fail(pos_, "invalid number");
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
        }
        bool integral = !negative;
        if (consume('.')) {
            integral = false;
            const auto first = pos_;
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
            if (first == pos_) json_fail(pos_, "fraction requires digits");
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            integral = false;
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
            const auto first = pos_;
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
            if (first == pos_) json_fail(pos_, "exponent requires digits");
        }
        if (!integral) {
            const std::string token(text_.substr(begin, pos_ - begin));
            char* end = nullptr;
            const double value = std::strtod(token.c_str(), &end);
            if (end != token.c_str() + token.size() || !std::isfinite(value)) json_fail(begin, "invalid number");
            return JsonValue{value};
        }
        std::uint64_t value = 0;
        for (std::size_t i = begin; i < pos_; ++i) {
            const auto digit = static_cast<std::uint64_t>(text_[i] - '0');
            if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
                json_fail(begin, "integer overflow");
            value = value * 10 + digit;
        }
        return JsonValue{value};
    }

    JsonValue parse_value() {
        skip_space();
        if (pos_ == text_.size()) json_fail(pos_, "expected value");
        if (text_[pos_] == '"') return JsonValue{parse_string()};
        if (consume('{')) {
            JsonValue::Object object;
            skip_space();
            if (consume('}')) return JsonValue{std::move(object)};
            while (true) {
                skip_space();
                if (pos_ == text_.size() || text_[pos_] != '"') json_fail(pos_, "object key must be a string");
                auto key = parse_string();
                skip_space(); expect(':');
                auto value = parse_value();
                if (!object.emplace(std::move(key), std::move(value)).second) json_fail(pos_, "duplicate object key");
                skip_space();
                if (consume('}')) break;
                expect(',');
            }
            return JsonValue{std::move(object)};
        }
        if (consume('[')) {
            JsonValue::Array array;
            skip_space();
            if (consume(']')) return JsonValue{std::move(array)};
            while (true) {
                array.push_back(parse_value());
                skip_space();
                if (consume(']')) break;
                expect(',');
            }
            return JsonValue{std::move(array)};
        }
        if (text_.substr(pos_, 4) == "true") { pos_ += 4; return JsonValue{true}; }
        if (text_.substr(pos_, 5) == "false") { pos_ += 5; return JsonValue{false}; }
        if (text_.substr(pos_, 4) == "null") { pos_ += 4; return JsonValue{nullptr}; }
        return parse_number();
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

const JsonValue::Object& as_object(const JsonValue& value, const char* field) {
    if (const auto* object = std::get_if<JsonValue::Object>(&value.value)) return *object;
    throw std::runtime_error(std::string("HomeQuant manifest field must be an object: ") + field);
}

const JsonValue::Array& as_array(const JsonValue& value, const char* field) {
    if (const auto* array = std::get_if<JsonValue::Array>(&value.value)) return *array;
    throw std::runtime_error(std::string("HomeQuant manifest field must be an array: ") + field);
}

const std::string& as_string(const JsonValue& value, const char* field) {
    if (const auto* string = std::get_if<std::string>(&value.value)) return *string;
    throw std::runtime_error(std::string("HomeQuant manifest field must be a string: ") + field);
}

std::uint64_t as_uint(const JsonValue& value, const char* field) {
    if (const auto* integer = std::get_if<std::uint64_t>(&value.value)) return *integer;
    throw std::runtime_error(std::string("HomeQuant manifest field must be an unsigned integer: ") + field);
}

const JsonValue& required(const JsonValue::Object& object, std::string_view key) {
    const auto it = object.find(key);
    if (it == object.end()) throw std::runtime_error("HomeQuant manifest is missing field: " + std::string(key));
    return it->second;
}

safetensors::DType parse_dtype(const std::string& dtype) {
    if (dtype == "torch.float32") return safetensors::DType::F32;
    if (dtype == "torch.float16") return safetensors::DType::F16;
    if (dtype == "torch.bfloat16") return safetensors::DType::BF16;
    if (dtype == "torch.float64") return safetensors::DType::F64;
    if (dtype == "torch.int8") return safetensors::DType::I8;
    if (dtype == "torch.uint8") return safetensors::DType::U8;
    if (dtype == "torch.int16") return safetensors::DType::I16;
    if (dtype == "torch.int32") return safetensors::DType::I32;
    if (dtype == "torch.int64") return safetensors::DType::I64;
    if (dtype == "torch.bool") return safetensors::DType::Bool;
    throw std::runtime_error("unsupported HomeQuant tensor dtype: " + dtype);
}

std::vector<std::uint64_t> parse_shape(const JsonValue& value) {
    std::vector<std::uint64_t> shape;
    for (const auto& dim : as_array(value, "shape")) {
        const auto extent = as_uint(dim, "shape dimension");
        if (extent == 0) throw std::runtime_error("HomeQuant tensor dimensions must be positive");
        shape.push_back(extent);
    }
    return shape;
}

void validate_file_name(const std::string& file) {
    const std::filesystem::path path(file);
    if (file.empty() || path.is_absolute()) throw std::runtime_error("HomeQuant manifest file must be relative");
    for (const auto& part : path) {
        if (part == "..") throw std::runtime_error("HomeQuant manifest file escapes checkpoint directory");
    }
}

std::vector<std::int64_t> to_signed_shape(const std::vector<std::uint64_t>& shape) {
    std::vector<std::int64_t> result;
    result.reserve(shape.size());
    for (const auto dimension : shape) {
        if (dimension > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            throw std::runtime_error("HomeQuant tensor dimension exceeds int64 range");
        result.push_back(static_cast<std::int64_t>(dimension));
    }
    return result;
}

}  // namespace

struct HomeQuantCheckpointStore::Impl {
    std::filesystem::path root;
    std::map<std::string, HomeQuantTensorInfo, std::less<>> entries;
    mutable std::mutex mutex;
    mutable std::map<std::string, std::unique_ptr<safetensors::File>, std::less<>> files;

    const safetensors::File& file_for(const std::string& name) const {
        const auto it = entries.find(name);
        if (it == entries.end()) throw std::out_of_range("HomeQuant tensor not found: " + name);
        std::lock_guard lock(mutex);
        auto file_it = files.find(it->second.file);
        if (file_it == files.end()) {
            const auto path = root / it->second.file;
            if (!std::filesystem::is_regular_file(path))
                throw std::runtime_error("HomeQuant manifest references missing file: " + it->second.file);
            file_it = files.emplace(it->second.file,
                                    std::make_unique<safetensors::File>(path.string())).first;
            validate_payloads(it->second, *file_it->second);
        }
        return *file_it->second;
    }

    static void validate_payloads(const HomeQuantTensorInfo& entry, const safetensors::File& file) {
        if (entry.kind == HomeQuantTensorKind::QuantizedLinearWeight) {
            if (!file.contains("packed") || !file.contains("scales"))
                throw std::runtime_error("HomeQuant packed tensor file must contain packed and scales payloads: " + entry.name);
            if (entry.shape.size() != 2 || entry.group_size != static_cast<int>(entry.shape[1]) ||
                (entry.shape[1] % 4) != 0)
                throw std::runtime_error("unsupported HomeQuant quantized tensor dimensions: " + entry.name);
            const auto n = entry.shape[0];
            const auto k = entry.shape[1];
            const auto& packed = file.tensor("packed");
            const auto& scales = file.tensor("scales");
            constexpr auto max_size = std::numeric_limits<std::uint64_t>::max();
            if (n > max_size / (k / 4) / 3)
                throw std::runtime_error("HomeQuant packed tensor dimensions overflow byte size: " + entry.name);
            if (packed.dtype != safetensors::DType::U8 ||
                packed.byte_size != n * (k / 4) * 3 ||
                scales.dtype != safetensors::DType::F32 || scales.shape != std::vector<std::uint64_t>{n, 1})
                throw std::runtime_error("HomeQuant packed/scales payload metadata mismatch: " + entry.name);
        } else {
            if (!file.contains("tensor"))
                throw std::runtime_error("HomeQuant excluded tensor file must contain a tensor payload: " + entry.name);
            const auto& tensor = file.tensor("tensor");
            if (tensor.dtype != entry.dtype || tensor.shape != entry.shape)
                throw std::runtime_error("HomeQuant excluded tensor metadata mismatch: " + entry.name);
        }
    }

    const safetensors::TensorInfo& payload(const HomeQuantTensorInfo& entry,
                                           HomeQuantPayload payload_kind) const {
        const auto& file = file_for(entry.name);
        if (entry.kind == HomeQuantTensorKind::QuantizedLinearWeight) {
            if (payload_kind == HomeQuantPayload::Tensor)
                throw std::invalid_argument("quantized HomeQuant tensor has packed and scales payloads");
            return file.tensor(payload_kind == HomeQuantPayload::Packed ? "packed" : "scales");
        }
        if (payload_kind != HomeQuantPayload::Tensor)
            throw std::invalid_argument("excluded HomeQuant tensor has only a tensor payload");
        return file.tensor("tensor");
    }
};

HomeQuantCheckpointStore::HomeQuantCheckpointStore(std::filesystem::path checkpoint_dir)
    : impl_(std::make_unique<Impl>()) {
    if (!std::filesystem::is_directory(checkpoint_dir))
        throw std::runtime_error("HomeQuant checkpoint directory does not exist: " + checkpoint_dir.string());
    impl_->root = std::filesystem::canonical(checkpoint_dir);
    std::ifstream input(impl_->root / "manifest.json", std::ios::binary);
    if (!input) throw std::runtime_error("HomeQuant checkpoint is missing manifest.json");
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto root = JsonParser(text).parse();
    const auto& fields = as_object(root, "root");
    if (as_string(required(fields, "format"), "format") != "homequant.model" ||
        as_uint(required(fields, "version"), "version") != 1)
        throw std::runtime_error("unsupported HomeQuant manifest format or version");
    const auto& raw_entries = as_object(required(fields, "entries"), "entries");
    for (const auto& [name, raw_value] : raw_entries) {
        const auto& raw = as_object(raw_value, "entry");
        HomeQuantTensorInfo info;
        info.name = name;
        info.file = as_string(required(raw, "file"), "file");
        validate_file_name(info.file);
        info.shape = parse_shape(required(raw, "shape"));
        const auto& kind = as_string(required(raw, "kind"), "kind");
        if (kind == "quantized_linear_weight") {
            info.kind = HomeQuantTensorKind::QuantizedLinearWeight;
            info.dtype = safetensors::DType::I8;
            const auto& packing = as_string(required(raw, "packing"), "packing");
            const auto& codes = as_string(required(raw, "codes"), "codes");
            if (packing != "int6-twos-complement-le-4x3" || codes != "symmetric-int6-minus31-to31")
                throw std::runtime_error("unsupported HomeQuant INT6 packing or code range: " + name);
            const auto& activation = as_string(required(raw, "activation"), "activation");
            if (activation != "dynamic-symmetric-per-token-int8")
                throw std::runtime_error("unsupported HomeQuant activation quantization: " + name);
            const auto group_size = as_uint(required(raw, "group_size"), "group_size");
            if (group_size > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("HomeQuant group_size exceeds int range: " + name);
            info.group_size = static_cast<int>(group_size);
            if (info.shape.size() != 2 || info.shape[1] != group_size || info.shape[1] % 4 != 0)
                throw std::runtime_error("HomeQuant group_size must equal K and K must be divisible by 4: " + name);
        } else if (kind == "excluded_tensor") {
            info.kind = HomeQuantTensorKind::ExcludedTensor;
            info.dtype = parse_dtype(as_string(required(raw, "dtype"), "dtype"));
        } else {
            throw std::runtime_error("unsupported HomeQuant manifest entry kind: " + kind);
        }
        if (!impl_->entries.emplace(name, std::move(info)).second)
            throw std::runtime_error("duplicate HomeQuant manifest entry: " + name);
    }
    if (impl_->entries.empty()) throw std::runtime_error("HomeQuant manifest has no tensor entries");
}

HomeQuantCheckpointStore::~HomeQuantCheckpointStore() = default;

const std::filesystem::path& HomeQuantCheckpointStore::root_dir() const noexcept { return impl_->root; }

bool HomeQuantCheckpointStore::contains(std::string_view name) const {
    return impl_->entries.find(name) != impl_->entries.end();
}

const HomeQuantTensorInfo& HomeQuantCheckpointStore::info(std::string_view name) const {
    const auto it = impl_->entries.find(name);
    if (it == impl_->entries.end()) throw std::out_of_range("HomeQuant tensor not found: " + std::string(name));
    return it->second;
}

const safetensors::TensorInfo& HomeQuantCheckpointStore::payload_info(
    std::string_view name, HomeQuantPayload payload) const {
    return impl_->payload(info(name), payload);
}

std::vector<std::byte> HomeQuantCheckpointStore::load_cpu(
    std::string_view name, HomeQuantPayload payload) const {
    (void)payload_info(name, payload);
    const auto& entry = info(name);
    const auto& file = impl_->file_for(entry.name);
    const char* key = entry.kind == HomeQuantTensorKind::QuantizedLinearWeight
        ? (payload == HomeQuantPayload::Packed ? "packed" : payload == HomeQuantPayload::Scales ? "scales" : nullptr)
        : (payload == HomeQuantPayload::Tensor ? "tensor" : nullptr);
    if (key == nullptr) throw std::invalid_argument("invalid HomeQuant payload for tensor kind: " + entry.name);
    return file.load_cpu(key);
}

void HomeQuantCheckpointStore::load_cpu_range(std::string_view name,
                                               HomeQuantPayload payload,
                                               std::uint64_t byte_offset,
                                               std::size_t byte_size,
                                               void* dst) const {
    const auto& payload_metadata = payload_info(name, payload);
    const auto& file = impl_->file_for(std::string(name));
    const auto& entry = info(name);
    const char* key = entry.kind == HomeQuantTensorKind::QuantizedLinearWeight
        ? (payload == HomeQuantPayload::Packed ? "packed" : "scales") : "tensor";
    if (byte_offset > payload_metadata.byte_size || byte_size > payload_metadata.byte_size - byte_offset)
        throw std::out_of_range("HomeQuant payload slice is out of bounds: " + std::string(name));
    file.load_cpu_range(key, byte_offset, byte_size, dst);
}

cuda::DeviceTensor HomeQuantCheckpointStore::load_device(
    std::string_view name, HomeQuantPayload payload, cuda::DeviceBufferPool& pool) const {
    const auto& metadata = payload_info(name, payload);
    const auto& file = impl_->file_for(std::string(name));
    const auto& entry = info(name);
    const char* key = entry.kind == HomeQuantTensorKind::QuantizedLinearWeight
        ? (payload == HomeQuantPayload::Packed ? "packed" : "scales") : "tensor";
    auto lease = file.load_cuda(key, pool);
    return cuda::DeviceTensor(std::move(lease), metadata.dtype, to_signed_shape(metadata.shape));
}

cuda::DeviceTensor HomeQuantCheckpointStore::load_device_range(
    std::string_view name,
    HomeQuantPayload payload,
    safetensors::DType dtype,
    std::vector<std::int64_t> shape,
    std::uint64_t byte_offset,
    std::size_t byte_size,
    cuda::DeviceBufferPool& pool) const {
    const auto& entry = info(name);
    const auto& metadata = impl_->payload(entry, payload);
    if (dtype != metadata.dtype)
        throw std::invalid_argument("requested HomeQuant payload dtype does not match Safetensors metadata: " + std::string(name));
    const auto& file = impl_->file_for(entry.name);
    const char* key = entry.kind == HomeQuantTensorKind::QuantizedLinearWeight
        ? (payload == HomeQuantPayload::Packed ? "packed" : "scales") : "tensor";
    auto lease = file.load_cuda_range(key, byte_offset, byte_size, pool);
    return cuda::DeviceTensor(std::move(lease), dtype, std::move(shape));
}

}  // namespace homeengine::runtime
