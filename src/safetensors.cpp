#include "homeengine/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <variant>

namespace homeengine::safetensors {
namespace {

constexpr std::uint64_t kMaximumHeaderBytes = 100ULL * 1024 * 1024;

struct JsonValue {
    using Object = std::map<std::string, JsonValue, std::less<>>;
    using Array = std::vector<JsonValue>;
    std::variant<std::nullptr_t, bool, std::uint64_t, std::string, Array, Object> value;
};

[[noreturn]] void json_error(std::size_t at, const char* message) {
    throw std::runtime_error("invalid Safetensors JSON at byte " + std::to_string(at) + ": " + message);
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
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
    explicit JsonParser(std::string_view input) : input_(input) {}

    JsonValue parse() {
        skip_ws();
        JsonValue result = parse_value();
        skip_ws();
        if (pos_ != input_.size()) json_error(pos_, "trailing data");
        return result;
    }

private:
    void skip_ws() {
        while (pos_ < input_.size() && (input_[pos_] == ' ' || input_[pos_] == '\n' ||
               input_[pos_] == '\r' || input_[pos_] == '\t')) ++pos_;
    }

    bool consume(char c) {
        if (pos_ < input_.size() && input_[pos_] == c) { ++pos_; return true; }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) json_error(pos_, "unexpected character");
    }

    std::uint32_t hex4() {
        if (input_.size() - pos_ < 4) json_error(pos_, "truncated unicode escape");
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = input_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
            else json_error(pos_ - 1, "invalid unicode escape");
        }
        return value;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < input_.size()) {
            const auto c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) json_error(pos_ - 1, "control character in string");
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (pos_ == input_.size()) json_error(pos_, "truncated escape");
            switch (input_[pos_++]) {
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
                        if (input_.size() - pos_ < 6 || input_[pos_] != '\\' || input_[pos_ + 1] != 'u')
                            json_error(pos_, "unpaired high surrogate");
                        pos_ += 2;
                        const std::uint32_t low = hex4();
                        if (low < 0xdc00 || low > 0xdfff) json_error(pos_ - 4, "invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
                        json_error(pos_ - 4, "unpaired low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: json_error(pos_ - 1, "invalid escape");
            }
        }
        json_error(pos_, "unterminated string");
    }

    JsonValue parse_number() {
        const std::size_t begin = pos_;
        if (consume('-')) json_error(begin, "negative numbers are not supported in Safetensors headers");
        if (consume('0')) {
            if (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
                json_error(pos_, "leading zero in number");
        } else {
            if (pos_ == input_.size() || input_[pos_] < '1' || input_[pos_] > '9') json_error(pos_, "invalid number");
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        }
        if (pos_ < input_.size() && (input_[pos_] == '.' || input_[pos_] == 'e' || input_[pos_] == 'E'))
            json_error(pos_, "non-integral number in Safetensors header");
        std::uint64_t value = 0;
        for (std::size_t i = begin; i < pos_; ++i) {
            const auto digit = static_cast<std::uint64_t>(input_[i] - '0');
            if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
                json_error(begin, "integer overflow");
            value = value * 10 + digit;
        }
        return JsonValue{value};
    }

    JsonValue parse_value() {
        skip_ws();
        if (pos_ == input_.size()) json_error(pos_, "expected value");
        if (input_[pos_] == '"') return JsonValue{parse_string()};
        if (input_[pos_] == '{') {
            ++pos_;
            JsonValue::Object object;
            skip_ws();
            if (consume('}')) return JsonValue{std::move(object)};
            while (true) {
                skip_ws();
                if (pos_ == input_.size() || input_[pos_] != '"') json_error(pos_, "object key must be a string");
                std::string key = parse_string();
                skip_ws(); expect(':');
                JsonValue value = parse_value();
                if (!object.emplace(std::move(key), std::move(value)).second) json_error(pos_, "duplicate object key");
                skip_ws();
                if (consume('}')) break;
                expect(',');
            }
            return JsonValue{std::move(object)};
        }
        if (input_[pos_] == '[') {
            ++pos_;
            JsonValue::Array array;
            skip_ws();
            if (consume(']')) return JsonValue{std::move(array)};
            while (true) {
                array.push_back(parse_value());
                skip_ws();
                if (consume(']')) break;
                expect(',');
            }
            return JsonValue{std::move(array)};
        }
        if (input_[pos_] == '-' || (input_[pos_] >= '0' && input_[pos_] <= '9')) return parse_number();
        if (input_.substr(pos_, 4) == "true") { pos_ += 4; return JsonValue{true}; }
        if (input_.substr(pos_, 5) == "false") { pos_ += 5; return JsonValue{false}; }
        if (input_.substr(pos_, 4) == "null") { pos_ += 4; return JsonValue{nullptr}; }
        json_error(pos_, "invalid value");
    }

    std::string_view input_;
    std::size_t pos_ = 0;
};

const JsonValue::Object& as_object(const JsonValue& value, const char* what) {
    if (const auto* result = std::get_if<JsonValue::Object>(&value.value)) return *result;
    throw std::runtime_error(std::string("Safetensors ") + what + " must be an object");
}

const JsonValue::Array& as_array(const JsonValue& value, const char* what) {
    if (const auto* result = std::get_if<JsonValue::Array>(&value.value)) return *result;
    throw std::runtime_error(std::string("Safetensors ") + what + " must be an array");
}

const std::string& as_string(const JsonValue& value, const char* what) {
    if (const auto* result = std::get_if<std::string>(&value.value)) return *result;
    throw std::runtime_error(std::string("Safetensors ") + what + " must be a string");
}

std::uint64_t as_uint(const JsonValue& value, const char* what) {
    if (const auto* result = std::get_if<std::uint64_t>(&value.value)) return *result;
    throw std::runtime_error(std::string("Safetensors ") + what + " must be an unsigned integer");
}

const JsonValue& required(const JsonValue::Object& object, std::string_view key, const char* what) {
    const auto it = object.find(key);
    if (it == object.end()) throw std::runtime_error(std::string("Safetensors tensor missing ") + what);
    return it->second;
}

DType parse_dtype(std::string_view dtype) {
    if (dtype == "F64") return DType::F64;
    if (dtype == "F32") return DType::F32;
    if (dtype == "F16") return DType::F16;
    if (dtype == "BF16") return DType::BF16;
    if (dtype == "I64") return DType::I64;
    if (dtype == "I32") return DType::I32;
    if (dtype == "I16") return DType::I16;
    if (dtype == "I8") return DType::I8;
    if (dtype == "U8") return DType::U8;
    if (dtype == "BOOL") return DType::Bool;
    if (dtype == "F8_E4M3") return DType::F8_E4M3;
    if (dtype == "F8_E5M2") return DType::F8_E5M2;
    throw std::runtime_error("unsupported Safetensors dtype: " + std::string(dtype));
}

std::uint64_t checked_nbytes(const std::vector<std::uint64_t>& shape, DType dtype) {
    std::uint64_t elements = 1;
    for (const auto dim : shape) {
        if (dim != 0 && elements > std::numeric_limits<std::uint64_t>::max() / dim)
            throw std::runtime_error("Safetensors tensor shape overflows element count");
        elements *= dim;
    }
    const auto item_size = static_cast<std::uint64_t>(dtype_size(dtype));
    if (elements > std::numeric_limits<std::uint64_t>::max() / item_size)
        throw std::runtime_error("Safetensors tensor byte size overflows");
    return elements * item_size;
}

std::uint64_t read_u64_le(const std::byte* data) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(std::to_integer<unsigned char>(data[i])) << (8 * i);
    return value;
}

}  // namespace

std::string_view dtype_name(DType dtype) noexcept {
    switch (dtype) {
        case DType::F64: return "F64";
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::I64: return "I64";
        case DType::I32: return "I32";
        case DType::I16: return "I16";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::Bool: return "BOOL";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
    }
    return "unknown";
}

std::size_t dtype_size(DType dtype) noexcept {
    switch (dtype) {
        case DType::F64: case DType::I64: return 8;
        case DType::F32: case DType::I32: return 4;
        case DType::F16: case DType::BF16: case DType::I16: return 2;
        case DType::I8: case DType::U8: case DType::Bool:
        case DType::F8_E4M3: case DType::F8_E5M2: return 1;
    }
    return 0;
}

struct File::Impl {
    std::string path;
    int fd = -1;
    const std::byte* mapping = nullptr;
    std::size_t file_size = 0;
    std::uint64_t payload_offset = 0;
    std::uint64_t payload_size = 0;
    std::vector<TensorInfo> tensors;
    std::map<std::string, std::size_t, std::less<>> by_name;

    ~Impl() {
        if (mapping != nullptr) munmap(const_cast<std::byte*>(mapping), file_size);
        if (fd >= 0) close(fd);
    }
};

File::File(std::string path) : impl_(std::make_unique<Impl>()) {
    impl_->path = std::move(path);
    impl_->fd = open(impl_->path.c_str(), O_RDONLY | O_CLOEXEC);
    if (impl_->fd < 0) throw std::runtime_error("cannot open Safetensors file '" + impl_->path + "': " + std::strerror(errno));
    struct stat st {};
    if (fstat(impl_->fd, &st) != 0) throw std::runtime_error("cannot stat Safetensors file: " + std::string(std::strerror(errno)));
    if (st.st_size < 8) throw std::runtime_error("Safetensors file is shorter than its 8-byte header length");
    if (static_cast<std::uintmax_t>(st.st_size) > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("Safetensors file exceeds process address space");
    impl_->file_size = static_cast<std::size_t>(st.st_size);
    void* mapped = mmap(nullptr, impl_->file_size, PROT_READ, MAP_PRIVATE, impl_->fd, 0);
    if (mapped == MAP_FAILED) throw std::runtime_error("cannot map Safetensors file: " + std::string(std::strerror(errno)));
    impl_->mapping = static_cast<const std::byte*>(mapped);

    const std::uint64_t header_size = read_u64_le(impl_->mapping);
    if (header_size == 0 || header_size > kMaximumHeaderBytes)
        throw std::runtime_error("Safetensors header size is zero or exceeds 100 MiB");
    if (header_size > impl_->file_size - 8) throw std::runtime_error("Safetensors header extends past end of file");
    const std::uint64_t payload_offset = 8 + header_size;
    impl_->payload_offset = payload_offset;
    impl_->payload_size = static_cast<std::uint64_t>(impl_->file_size) - payload_offset;
    const auto header = std::string_view(reinterpret_cast<const char*>(impl_->mapping + 8), static_cast<std::size_t>(header_size));
    const JsonValue root = JsonParser(header).parse();
    const auto& root_object = as_object(root, "header");

    for (const auto& [name, value] : root_object) {
        if (name == "__metadata__") {
            const auto& metadata = as_object(value, "metadata");
            for (const auto& [key, item] : metadata) {
                (void)key;
                (void)as_string(item, "metadata value");
            }
            continue;
        }
        const auto& item = as_object(value, "tensor descriptor");
        TensorInfo info;
        info.name = name;
        info.dtype = parse_dtype(as_string(required(item, "dtype", "dtype"), "dtype"));
        const auto& shape = as_array(required(item, "shape", "shape"), "tensor shape");
        info.shape.reserve(shape.size());
        for (const auto& dim : shape) info.shape.push_back(as_uint(dim, "shape dimension"));
        const auto& offsets = as_array(required(item, "data_offsets", "data_offsets"), "data_offsets");
        if (offsets.size() != 2) throw std::runtime_error("Safetensors data_offsets must contain exactly two values");
        const std::uint64_t begin = as_uint(offsets[0], "data_offsets start");
        const std::uint64_t end = as_uint(offsets[1], "data_offsets end");
        if (end < begin) throw std::runtime_error("Safetensors tensor has reversed data_offsets: " + name);
        if (end > impl_->payload_size) throw std::runtime_error("Safetensors tensor data_offsets exceed payload: " + name);
        info.data_offset = begin;
        info.byte_size = end - begin;
        if (info.byte_size != checked_nbytes(info.shape, info.dtype))
            throw std::runtime_error("Safetensors tensor byte size does not match shape/dtype: " + name);
        if (!impl_->by_name.emplace(name, impl_->tensors.size()).second)
            throw std::runtime_error("duplicate Safetensors tensor name: " + name);
        impl_->tensors.push_back(std::move(info));
    }
    if (impl_->tensors.empty()) throw std::runtime_error("Safetensors header contains no tensors");

    std::vector<const TensorInfo*> ranges;
    ranges.reserve(impl_->tensors.size());
    for (const auto& info : impl_->tensors) ranges.push_back(&info);
    std::sort(ranges.begin(), ranges.end(), [](const auto* a, const auto* b) {
        return a->data_offset < b->data_offset || (a->data_offset == b->data_offset && a->byte_size < b->byte_size);
    });
    std::uint64_t cursor = 0;
    for (const auto* info : ranges) {
        if (info->data_offset != cursor)
            throw std::runtime_error(info->data_offset < cursor ? "overlapping Safetensors tensor payloads" : "gap in Safetensors tensor payload");
        cursor += info->byte_size;
    }
    if (cursor != impl_->payload_size) throw std::runtime_error("Safetensors tensor ranges do not cover the complete payload");
}

File::~File() = default;
File::File(File&&) noexcept = default;
File& File::operator=(File&&) noexcept = default;

const std::string& File::path() const noexcept { return impl_->path; }
std::uint64_t File::payload_size() const noexcept { return impl_->payload_size; }
const std::vector<TensorInfo>& File::tensors() const noexcept { return impl_->tensors; }
const std::byte* File::payload_data(std::uint64_t offset) const noexcept {
    return impl_->mapping + impl_->payload_offset + offset;
}

bool File::contains(std::string_view name) const noexcept {
    return impl_->by_name.find(name) != impl_->by_name.end();
}

const TensorInfo& File::tensor(std::string_view name) const {
    const auto it = impl_->by_name.find(name);
    if (it == impl_->by_name.end()) throw std::out_of_range("Safetensors tensor not found: " + std::string(name));
    return impl_->tensors[it->second];
}

std::vector<std::byte> File::load_cpu(std::string_view name) const {
    const auto& info = tensor(name);
    if (info.byte_size > std::numeric_limits<std::size_t>::max()) throw std::runtime_error("tensor exceeds CPU address space");
    std::vector<std::byte> result(static_cast<std::size_t>(info.byte_size));
    if (!result.empty()) std::memcpy(result.data(), impl_->mapping + impl_->payload_offset + info.data_offset, result.size());
    return result;
}

void File::load_cpu_range(std::string_view name,
                          std::uint64_t byte_offset,
                          std::size_t byte_size,
                          void* dst) const {
    const auto& info = tensor(name);
    if (byte_offset > info.byte_size || byte_size > info.byte_size - byte_offset) {
        throw std::out_of_range("Safetensors tensor slice out of bounds: " + std::string(name));
    }
    if (byte_size == 0) return;
    if (dst == nullptr) throw std::invalid_argument("load_cpu_range destination must not be null");
    std::memcpy(dst, impl_->mapping + impl_->payload_offset + info.data_offset + byte_offset, byte_size);
}

void File::advise_drop_cache(std::string_view name) const noexcept {
    const auto it = impl_->by_name.find(name);
    if (it == impl_->by_name.end()) return;
    const auto& info = impl_->tensors[it->second];
    const auto offset = impl_->payload_offset + info.data_offset;
    if (info.byte_size != 0) (void)posix_fadvise(impl_->fd, static_cast<off_t>(offset), static_cast<off_t>(info.byte_size), POSIX_FADV_DONTNEED);
}

}  // namespace homeengine::safetensors
