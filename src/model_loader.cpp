#include "homeengine/model_loader.hpp"
#include "homeengine/runtime_profile.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace homeengine::runtime {
namespace {

// Minimal recursive-descent JSON reader for model.safetensors.index.json ("weight_map").
class IndexJsonParser {
public:
    explicit IndexJsonParser(std::string_view text) : text_(text) {}

    std::unordered_map<std::string, std::string> parse_weight_map() {
        skip_ws();
        expect('{');
        std::unordered_map<std::string, std::string> weight_map;
        skip_ws();
        if (peek() == '}') {
            advance();
            return weight_map;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            expect(':');
            skip_ws();
            if (key == "weight_map") {
                expect('{');
                skip_ws();
                if (peek() != '}') {
                    while (true) {
                        skip_ws();
                        std::string tname = parse_string();
                        skip_ws();
                        expect(':');
                        skip_ws();
                        std::string fname = parse_string();
                        weight_map.emplace(std::move(tname), std::move(fname));
                        skip_ws();
                        if (peek() == ',') {
                            advance();
                            continue;
                        }
                        if (peek() == '}') {
                            advance();
                            break;
                        }
                        throw std::runtime_error("malformed weight_map object in model.safetensors.index.json");
                    }
                } else {
                    advance();
                }
            } else {
                skip_value();
            }
            skip_ws();
            if (peek() == ',') {
                advance();
                continue;
            }
            if (peek() == '}') {
                advance();
                break;
            }
            throw std::runtime_error("malformed root object in model.safetensors.index.json");
        }
        return weight_map;
    }

private:
    void skip_ws() {
        while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= text_.size()) {
            throw std::runtime_error("unexpected end of JSON in model.safetensors.index.json");
        }
        return text_[pos_];
    }

    char advance() {
        char ch = peek();
        ++pos_;
        return ch;
    }

    void expect(char expected) {
        char got = advance();
        if (got != expected) {
            throw std::runtime_error(std::string("JSON syntax error: expected '") + expected + "'");
        }
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            char ch = advance();
            if (ch == '"') break;
            if (ch == '\\') {
                char esc = advance();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > text_.size()) {
                            throw std::runtime_error("truncated unicode escape in JSON");
                        }
                        unsigned int cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = text_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                            else throw std::runtime_error("invalid unicode escape in JSON");
                        }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else out.push_back('?');
                        break;
                    }
                    default: throw std::runtime_error("unsupported escape in JSON");
                }
            } else {
                out.push_back(ch);
            }
        }
        return out;
    }

    void skip_value() {
        skip_ws();
        char ch = peek();
        if (ch == '"') {
            (void)parse_string();
        } else if (ch == '{') {
            advance();
            skip_ws();
            if (peek() == '}') { advance(); return; }
            while (true) {
                skip_ws();
                (void)parse_string();
                skip_ws();
                expect(':');
                skip_value();
                skip_ws();
                if (peek() == ',') { advance(); continue; }
                expect('}');
                break;
            }
        } else if (ch == '[') {
            advance();
            skip_ws();
            if (peek() == ']') { advance(); return; }
            while (true) {
                skip_value();
                skip_ws();
                if (peek() == ',') { advance(); continue; }
                expect(']');
                break;
            }
        } else if (ch == 't') {
            for (char c : std::string_view("true")) expect(c);
        } else if (ch == 'f') {
            for (char c : std::string_view("false")) expect(c);
        } else if (ch == 'n') {
            for (char c : std::string_view("null")) expect(c);
        } else {
            while (pos_ < text_.size()) {
                char c = text_[pos_];
                if (std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' ||
                    c == '.' || c == 'e' || c == 'E') {
                    ++pos_;
                } else {
                    break;
                }
            }
        }
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("cannot open file: " + path.string());
    }
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::string out(sz, '\0');
    ifs.read(out.data(), static_cast<std::streamsize>(sz));
    return out;
}

}  // namespace

struct CheckpointStore::Impl {
    std::filesystem::path root;
    std::unordered_map<std::string, std::filesystem::path> tensor_to_shard;
    mutable std::mutex cache_mutex;
    mutable std::unordered_map<std::string, std::shared_ptr<safetensors::File>> open_shards;
    mutable std::unordered_set<std::string> validated_tensors;

    std::shared_ptr<safetensors::File> get_shard(const std::filesystem::path& path) const {
        const std::string key = path.string();
        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = open_shards.find(key);
        if (it != open_shards.end()) {
            return it->second;
        }
        auto file = std::make_shared<safetensors::File>(key);
        open_shards.emplace(key, file);
        return file;
    }

    std::pair<std::shared_ptr<safetensors::File>, std::string_view> locate(std::string_view name) const {
        auto it = tensor_to_shard.find(std::string(name));
        if (it == tensor_to_shard.end()) {
            throw std::out_of_range("tensor not found in checkpoint store: " + std::string(name));
        }
        auto file = get_shard(it->second);
        return {std::move(file), name};
    }
};

CheckpointStore::CheckpointStore(std::filesystem::path checkpoint_dir,
                                 std::vector<std::string> shard_files)
    : impl_(std::make_unique<Impl>()) {
    impl_->root = std::move(checkpoint_dir);
    if (!std::filesystem::exists(impl_->root)) {
        throw std::runtime_error("checkpoint directory does not exist: " + impl_->root.string());
    }

    if (!shard_files.empty()) {
        for (const auto& rel_or_abs : shard_files) {
            std::filesystem::path p(rel_or_abs);
            if (p.is_relative()) p = impl_->root / p;
            auto file = impl_->get_shard(p);
            for (const auto& info : file->tensors()) {
                impl_->tensor_to_shard.emplace(info.name, p);
            }
        }
        return;
    }

    if (!std::filesystem::exists(impl_->root / "model.safetensors.index.json")) {
        bool has_direct_safetensors = false;
        for (const auto& entry : std::filesystem::directory_iterator(impl_->root)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                has_direct_safetensors = true;
                break;
            }
        }
        if (!has_direct_safetensors &&
            std::filesystem::exists(impl_->root / "checkpoint" / "model.safetensors.index.json")) {
            impl_->root /= "checkpoint";
        }
    }

    const std::filesystem::path index_path = impl_->root / "model.safetensors.index.json";
    if (std::filesystem::exists(index_path)) {
        const std::string json = read_text_file(index_path);
        auto wmap = IndexJsonParser(json).parse_weight_map();
        if (wmap.empty()) {
            throw std::runtime_error("empty weight_map in " + index_path.string());
        }
        for (auto& [tname, shard_rel] : wmap) {
            impl_->tensor_to_shard.emplace(tname, impl_->root / shard_rel);
        }
        return;
    }

    std::vector<std::filesystem::path> discovered;
    for (const auto& entry : std::filesystem::directory_iterator(impl_->root)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            discovered.push_back(entry.path());
        }
    }
    std::sort(discovered.begin(), discovered.end());
    if (discovered.empty()) {
        throw std::runtime_error("no .safetensors shards or index found in " + impl_->root.string());
    }
    for (const auto& p : discovered) {
        auto file = impl_->get_shard(p);
        for (const auto& info : file->tensors()) {
            impl_->tensor_to_shard.emplace(info.name, p);
        }
    }
}

CheckpointStore::~CheckpointStore() = default;
CheckpointStore::CheckpointStore(CheckpointStore&&) noexcept = default;
CheckpointStore& CheckpointStore::operator=(CheckpointStore&&) noexcept = default;

const std::filesystem::path& CheckpointStore::root_dir() const noexcept {
    return impl_->root;
}

bool CheckpointStore::contains(std::string_view name) const {
    return impl_->tensor_to_shard.find(std::string(name)) != impl_->tensor_to_shard.end();
}

const safetensors::TensorInfo& CheckpointStore::info(std::string_view name) const {
    auto [file, tname] = impl_->locate(name);
    return file->tensor(tname);
}

const std::filesystem::path& CheckpointStore::shard_path(std::string_view name) const {
    auto it = impl_->tensor_to_shard.find(std::string(name));
    if (it == impl_->tensor_to_shard.end()) {
        throw std::out_of_range("tensor not found in checkpoint store: " + std::string(name));
    }
    return it->second;
}

void CheckpointStore::validate_tensor(std::string_view name,
                                      safetensors::DType expected_dtype,
                                      std::initializer_list<std::uint64_t> expected_shape) const {
    std::string cache_key(name);
    cache_key.push_back(':');
    cache_key += std::to_string(static_cast<int>(expected_dtype));
    for (const auto dim : expected_shape) {
        cache_key.push_back(':');
        cache_key += std::to_string(dim);
    }
    {
        std::lock_guard<std::mutex> lock(impl_->cache_mutex);
        if (impl_->validated_tensors.contains(cache_key)) return;
    }
    const auto& tinfo = info(name);
    if (tinfo.dtype != expected_dtype) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' dtype mismatch: expected "
            << safetensors::dtype_name(expected_dtype) << ", got "
            << safetensors::dtype_name(tinfo.dtype);
        throw std::runtime_error(oss.str());
    }
    if (tinfo.shape.size() != expected_shape.size() ||
        !std::equal(tinfo.shape.begin(), tinfo.shape.end(), expected_shape.begin())) {
        std::ostringstream oss;
        oss << "tensor '" << name << "' shape mismatch: expected [";
        bool first = true;
        for (auto d : expected_shape) {
            if (!first) oss << ", ";
            oss << d;
            first = false;
        }
        oss << "], got [";
        first = true;
        for (auto d : tinfo.shape) {
            if (!first) oss << ", ";
            oss << d;
            first = false;
        }
        oss << "]";
        throw std::runtime_error(oss.str());
    }
    {
        std::lock_guard<std::mutex> lock(impl_->cache_mutex);
        impl_->validated_tensors.insert(std::move(cache_key));
    }
}

std::vector<std::byte> CheckpointStore::load_cpu(std::string_view name) const {
    const bool profile_enabled = profile::safetensors_enabled();
    const auto start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto [file, tname] = impl_->locate(name);
    auto bytes = file->load_cpu(tname);
    if (profile_enabled) profile::record_safetensors_cpu(bytes.size(), std::chrono::steady_clock::now() - start);
    return bytes;
}

void CheckpointStore::load_cpu_range(std::string_view name,
                                     std::uint64_t byte_offset,
                                     std::size_t byte_size,
                                     void* dst) const {
    const bool profile_enabled = profile::safetensors_enabled();
    const auto start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto [file, tname] = impl_->locate(name);
    file->load_cpu_range(tname, byte_offset, byte_size, dst);
    if (profile_enabled) profile::record_safetensors_cpu(byte_size, std::chrono::steady_clock::now() - start);
}

cuda::DeviceTensor CheckpointStore::load_device(std::string_view name,
                                                cuda::DeviceBufferPool& pool) const {
    const bool profile_enabled = profile::safetensors_enabled();
    const auto start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto [file, tname] = impl_->locate(name);
    const auto& tinfo = file->tensor(tname);
    std::vector<std::int64_t> shape;
    shape.reserve(tinfo.shape.size());
    for (auto d : tinfo.shape) {
        shape.push_back(static_cast<std::int64_t>(d));
    }
    auto lease = file->load_cuda(tname, pool);
    if (profile_enabled) profile::record_safetensors_device(
        tinfo.byte_size, std::chrono::steady_clock::now() - start, name);
    return cuda::DeviceTensor(std::move(lease), tinfo.dtype, std::move(shape), 0);
}

cuda::DeviceTensor CheckpointStore::load_device_range(std::string_view name,
                                                      safetensors::DType dtype,
                                                      std::vector<std::int64_t> shape,
                                                      std::uint64_t byte_offset,
                                                      std::size_t byte_size,
                                                      cuda::DeviceBufferPool& pool) const {
    const bool profile_enabled = profile::safetensors_enabled();
    const auto start = profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto [file, tname] = impl_->locate(name);
    const auto& tinfo = file->tensor(tname);
    if (tinfo.dtype != dtype) {
        throw std::runtime_error("load_device_range dtype mismatch for " + std::string(name));
    }
    const std::size_t req_bytes = cuda::checked_tensor_bytes(dtype, shape);
    if (req_bytes != byte_size) {
        throw std::invalid_argument("load_device_range shape byte size does not match byte_size");
    }
    auto lease = file->load_cuda_range(tname, byte_offset, byte_size, pool);
    if (profile_enabled) profile::record_safetensors_device(
        byte_size, std::chrono::steady_clock::now() - start, name);
    return cuda::DeviceTensor(std::move(lease), dtype, std::move(shape), 0);
}

}  // namespace homeengine::runtime
