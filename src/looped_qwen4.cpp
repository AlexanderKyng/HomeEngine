#include "homeengine/looped_qwen4.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace homeengine::looped {

namespace {

// Minimal JSON parser (same scope/style as src/qwen38_checkpoint.cpp), sufficient
// for the flat adapter sidecar schema.
struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue, std::less<>>;
    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    Array array;
    Object object;

    [[nodiscard]] const JsonValue* find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
    [[nodiscard]] double as_number(double fallback) const {
        return kind == Kind::Number ? number : fallback;
    }
    [[nodiscard]] std::string as_string(std::string fallback) const {
        return kind == Kind::String ? string : fallback;
    }
    [[nodiscard]] bool as_bool(bool fallback) const {
        return kind == Kind::Bool ? boolean : fallback;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input, std::string source_name)
        : input_(input), source_(std::move(source_name)) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != input_.size()) fail("trailing characters");
        return v;
    }

private:
    std::string_view input_;
    std::string source_;
    std::size_t pos_ = 0;

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("JSON parse error in " + source_ + " at offset " +
                                 std::to_string(pos_) + ": " + msg);
    }
    void skip_ws() {
        while (pos_ < input_.size() &&
               (input_[pos_] == ' ' || input_[pos_] == '\t' || input_[pos_] == '\n' ||
                input_[pos_] == '\r'))
            ++pos_;
    }
    char peek() const {
        if (pos_ >= input_.size()) fail("unexpected end of input");
        return input_[pos_];
    }
    char take() {
        char c = peek();
        ++pos_;
        return c;
    }
    bool consume(char c) {
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }
    void expect(char c) {
        if (!consume(c)) fail(std::string("expected '") + c + "'");
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            char c = take();
            if (c == '"') return out;
            if (c == '\\') {
                char e = take();
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'u':
                        if (pos_ + 4 > input_.size()) fail("bad \\u escape");
                        pos_ += 4;  // sidecar schema is ASCII; keep raw
                        out += '?';
                        break;
                    default: out += e; break;
                }
            } else {
                out += c;
            }
        }
    }
    JsonValue parse_number() {
        std::size_t start = pos_;
        if (pos_ < input_.size() && (input_[pos_] == '-' || input_[pos_] == '+')) ++pos_;
        while (pos_ < input_.size() &&
               (std::isdigit(static_cast<unsigned char>(input_[pos_])) || input_[pos_] == '.' ||
                input_[pos_] == 'e' || input_[pos_] == 'E' || input_[pos_] == '-' ||
                input_[pos_] == '+'))
            ++pos_;
        if (start == pos_) fail("invalid number");
        JsonValue v;
        v.kind = JsonValue::Kind::Number;
        v.number = std::stod(std::string(input_.substr(start, pos_ - start)));
        return v;
    }
    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '"') {
            JsonValue v;
            v.kind = JsonValue::Kind::String;
            v.string = parse_string();
            return v;
        }
        if (c == '{') {
            take();
            JsonValue v;
            v.kind = JsonValue::Kind::Object;
            skip_ws();
            if (consume('}')) return v;
            while (true) {
                skip_ws();
                std::string key = parse_string();
                expect(':');
                v.object[std::move(key)] = parse_value();
                if (consume(',')) continue;
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            take();
            JsonValue v;
            v.kind = JsonValue::Kind::Array;
            skip_ws();
            if (consume(']')) return v;
            while (true) {
                v.array.push_back(parse_value());
                if (consume(',')) continue;
                expect(']');
                return v;
            }
        }
        if (input_.substr(pos_, 4) == "true") {
            pos_ += 4;
            JsonValue v;
            v.kind = JsonValue::Kind::Bool;
            v.boolean = true;
            return v;
        }
        if (input_.substr(pos_, 5) == "false") {
            pos_ += 5;
            JsonValue v;
            v.kind = JsonValue::Kind::Bool;
            v.boolean = false;
            return v;
        }
        if (input_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonValue{};
        }
        return parse_number();
    }
};

float decode_f32(const std::byte* p, safetensors::DType dtype) {
    switch (dtype) {
        case safetensors::DType::F32: {
            float v;
            std::memcpy(&v, p, 4);
            return v;
        }
        case safetensors::DType::F16: {
            std::uint16_t h;
            std::memcpy(&h, p, 2);
            std::uint32_t sign = (h >> 15) & 1u;
            std::uint32_t exp = (h >> 10) & 0x1fu;
            std::uint32_t man = h & 0x3ffu;
            std::uint32_t bits;
            if (exp == 0) {
                if (man == 0) {
                    bits = sign << 31;
                } else {
                    exp = 1;
                    while ((man & 0x400u) == 0) {
                        man <<= 1;
                        --exp;
                    }
                    man &= 0x3ffu;
                    bits = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
                }
            } else if (exp == 31) {
                bits = (sign << 31) | 0x7f800000u | (man << 13);
            } else {
                bits = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
            }
            float v;
            std::memcpy(&v, &bits, 4);
            return v;
        }
        case safetensors::DType::BF16: {
            std::uint16_t h;
            std::memcpy(&h, p, 2);
            std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
            float v;
            std::memcpy(&v, &bits, 4);
            return v;
        }
        default:
            throw std::runtime_error("looped_qwen4: unsupported adapter dtype (need F32/F16/BF16)");
    }
}

std::vector<float> tensor_to_f32(const LoopedQwen4Adapter::TensorView& t) {
    std::uint64_t acc = 1;
    for (auto d : t.shape) acc *= d;
    const std::size_t n = static_cast<std::size_t>(acc);
    const std::size_t elem = safetensors::dtype_size(t.dtype);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = decode_f32(t.data + i * elem, t.dtype);
    return out;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("looped_qwen4: cannot open " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

LoopedQwen4LoopConfig parse_loop_config(const JsonValue& root, const LoopedQwen4LoopConfig& fallback) {
    LoopedQwen4LoopConfig cfg = fallback;
    const JsonValue* lc = root.find("loop_config");
    if (lc == nullptr) lc = &root;
    if (auto* v = lc->find("core_start")) cfg.core_start = static_cast<int>(v->as_number(cfg.core_start));
    if (auto* v = lc->find("core_end")) cfg.core_end = static_cast<int>(v->as_number(cfg.core_end));
    if (auto* v = lc->find("num_passes")) cfg.num_passes = static_cast<int>(v->as_number(cfg.num_passes));
    if (auto* v = lc->find("max_passes")) cfg.max_passes = static_cast<int>(v->as_number(cfg.max_passes));
    if (auto* v = lc->find("max_trained_passes"))
        cfg.max_trained_passes = static_cast<int>(v->as_number(cfg.max_trained_passes));
    if (auto* v = lc->find("T_max"))
        cfg.max_trained_passes = static_cast<int>(v->as_number(cfg.max_trained_passes));
    if (auto* v = lc->find("hc_count")) cfg.hc_count = static_cast<int>(v->as_number(cfg.hc_count));
    if (auto* v = lc->find("hidden_size")) cfg.hidden_size = static_cast<int>(v->as_number(cfg.hidden_size));
    if (auto* v = lc->find("entry_rank")) cfg.entry_rank = static_cast<int>(v->as_number(cfg.entry_rank));
    if (auto* v = lc->find("mixer_rank")) cfg.mixer_rank = static_cast<int>(v->as_number(cfg.mixer_rank));
    if (auto* v = lc->find("mixer_source")) cfg.mixer_source = v->as_string(cfg.mixer_source);
    if (auto* v = lc->find("s_hat_mode")) cfg.s_hat_mode = v->as_string(cfg.s_hat_mode);
    if (auto* v = lc->find("delta_rms_match")) cfg.delta_rms_match = v->as_bool(cfg.delta_rms_match);
    if (auto* v = lc->find("per_pass_conditioning"))
        cfg.per_pass_conditioning = v->as_bool(cfg.per_pass_conditioning);
    if (auto* v = lc->find("loop_cd_omega")) cfg.loop_cd_omega = v->as_number(cfg.loop_cd_omega);
    if (auto* v = lc->find("loop_cd_ref")) cfg.loop_cd_ref = v->as_string(cfg.loop_cd_ref);
    if (auto* v = lc->find("loop_cd_rms_match")) cfg.loop_cd_rms_match = v->as_bool(cfg.loop_cd_rms_match);
    if (auto* v = lc->find("loop_cd_rms_mode")) cfg.loop_cd_rms_mode = v->as_string(cfg.loop_cd_rms_mode);
    if (auto* v = lc->find("mixer_layers")) {
        cfg.mixer_layers.clear();
        if (v->kind == JsonValue::Kind::Array)
            for (const auto& e : v->array)
                cfg.mixer_layers.push_back(static_cast<int>(e.as_number(0)));
    }
    return cfg;
}

void validate_config(const LoopedQwen4LoopConfig& cfg) {
    if (cfg.num_hidden_layers <= 0 || cfg.core_start <= 0 || cfg.core_end <= cfg.core_start ||
        cfg.core_end > cfg.num_hidden_layers)
        throw std::runtime_error("looped_qwen4: invalid core range");
    if (cfg.hc_count <= 0 || cfg.hidden_size <= 0 || cfg.entry_rank <= 0 || cfg.mixer_rank <= 0)
        throw std::runtime_error("looped_qwen4: invalid adapter dimensions");
    if (cfg.max_passes < 2) throw std::runtime_error("looped_qwen4: max_passes must be >= 2");
    if (cfg.num_passes < 1 || cfg.num_passes > cfg.max_passes)
        throw std::runtime_error("looped_qwen4: num_passes outside [1, max_passes]");
    if (cfg.max_trained_passes < 1 || cfg.max_trained_passes > cfg.max_passes)
        throw std::runtime_error("looped_qwen4: max_trained_passes outside [1, max_passes]");
    for (int lid : cfg.mixer_layers) {
        if (lid < cfg.core_start || lid >= cfg.core_end)
            throw std::runtime_error("looped_qwen4: mixer layer outside core range: " +
                                     std::to_string(lid));
    }
    if (cfg.mixer_source != "core_exit")
        throw std::runtime_error("looped_qwen4: unsupported mixer_source " + cfg.mixer_source);
    if (cfg.s_hat_mode != "rms_match")
        throw std::runtime_error("looped_qwen4: unsupported s_hat_mode " + cfg.s_hat_mode);
    if (cfg.loop_cd_ref != "first" && cfg.loop_cd_ref != "last")
        throw std::runtime_error("looped_qwen4: unsupported loop_cd_ref " + cfg.loop_cd_ref);
    if (cfg.loop_cd_rms_mode != "per_stream" && cfg.loop_cd_rms_mode != "global")
        throw std::runtime_error("looped_qwen4: unsupported loop_cd_rms_mode " + cfg.loop_cd_rms_mode);
}

bool is_zero_lora_b(const LoopedQwen4Adapter::TensorView& t) {
    std::uint64_t n = 1;
    for (auto d : t.shape) n *= d;
    const std::size_t elem = safetensors::dtype_size(t.dtype);
    for (std::uint64_t i = 0; i < n; ++i)
        for (std::size_t b = 0; b < elem; ++b)
            if (t.data[i * elem + b] != std::byte{0}) return false;
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// LoopedQwen4Adapter
// ---------------------------------------------------------------------------

LoopedQwen4Adapter LoopedQwen4Adapter::load(const std::filesystem::path& safetensors_path,
                                            const std::filesystem::path& json_path) {
    LoopedQwen4LoopConfig cfg;
    cfg.num_hidden_layers = 40;  // Qwen4-35B-A3B text trunk
    if (!json_path.empty()) {
        // Keep the text alive for the parser's string_view (a temporary would dangle).
        const std::string json_text = read_text_file(json_path);
        JsonParser parser(json_text, json_path.filename().string());
        cfg = parse_loop_config(parser.parse(), cfg);
    }
    validate_config(cfg);

    safetensors::File file(safetensors_path.string());
    LoopedQwen4Adapter adapter;
    adapter.config_ = cfg;
    const auto& infos = file.tensors();
    adapter.tensors_.reserve(infos.size());
    adapter.owned_blobs_.reserve(infos.size());  // views point into blobs; prevent reallocation
    std::uint64_t params = 0;
    bool zero_lora_only = true;
    for (const auto& info : infos) {
        if (info.name == "__metadata__") continue;
        adapter.owned_blobs_.push_back(file.load_cpu(info.name));
        TensorView view{info.name, info.dtype, info.shape, adapter.owned_blobs_.back().data()};
        std::uint64_t n = 1;
        for (auto d : info.shape) n *= d;
        params += n;
        if (info.name.size() >= 7 && info.name.compare(info.name.size() - 7, 7, ".lora_b") == 0) {
            if (!is_zero_lora_b(view)) zero_lora_only = false;
        }
        adapter.tensors_.push_back(view);
    }
    adapter.parameter_count_ = params;
    adapter.zero_lora_only_ = zero_lora_only;
    adapter.validate_shapes();
    return adapter;
}

LoopedQwen4Adapter LoopedQwen4Adapter::from_tensors(const LoopedQwen4LoopConfig& config,
                                                    const std::vector<TensorView>& tensors) {
    validate_config(config);
    LoopedQwen4Adapter adapter;
    adapter.config_ = config;
    adapter.tensors_ = tensors;
    std::uint64_t params = 0;
    bool zero_lora_only = true;
    for (const auto& t : tensors) {
        std::uint64_t n = 1;
        for (auto d : t.shape) n *= d;
        params += n;
        if (t.name.size() >= 7 && t.name.compare(t.name.size() - 7, 7, ".lora_b") == 0) {
            if (!is_zero_lora_b(t)) zero_lora_only = false;
        }
    }
    adapter.parameter_count_ = params;
    adapter.zero_lora_only_ = zero_lora_only;
    adapter.validate_shapes();
    return adapter;
}

void LoopedQwen4Adapter::validate_shapes() const {
    const int hc = config_.hc_count * config_.hidden_size;
    const int rank_e = config_.entry_rank;
    const int rank_m = config_.mixer_rank;
    const int slots = config_.max_passes - 1;
    auto need = [&](std::string_view name, std::initializer_list<std::uint64_t> shape) {
        f32(name, shape);  // throws on missing/mismatch
    };
    need("workspace_entry.entry_a", {static_cast<std::uint64_t>(rank_e), static_cast<std::uint64_t>(2 * hc)});
    need("workspace_entry.entry_b", {static_cast<std::uint64_t>(hc), static_cast<std::uint64_t>(rank_e)});
    need("workspace_entry.norm_a.weight", {static_cast<std::uint64_t>(hc)});
    need("workspace_entry.norm_s.weight", {static_cast<std::uint64_t>(hc)});
    need("workspace_entry.g_state_base", {static_cast<std::uint64_t>(hc)});
    need("workspace_entry.g_mix_base", {static_cast<std::uint64_t>(hc)});
    if (config_.per_pass_conditioning) {
        need("workspace_entry.g_state_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
        need("workspace_entry.g_state_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
        need("workspace_entry.g_mix_pass", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
        need("workspace_entry.g_mix_rem", {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
    }
    const auto offsets = config_.mixer_core_offsets();
    for (int slot = 0; slot < static_cast<int>(offsets.size()); ++slot) {
        const std::string pfx = "core_steps." + std::to_string(offsets[slot]) + ".mixer.";
        need((pfx + "mix_a").c_str(), {static_cast<std::uint64_t>(rank_m), static_cast<std::uint64_t>(hc)});
        need((pfx + "mix_b").c_str(), {static_cast<std::uint64_t>(hc), static_cast<std::uint64_t>(rank_m)});
        need((pfx + "norm.weight").c_str(), {static_cast<std::uint64_t>(hc)});
        need((pfx + "gamma").c_str(), {static_cast<std::uint64_t>(hc)});
        need((pfx + "delta_kappa").c_str(), {static_cast<std::uint64_t>(hc)});
        if (config_.per_pass_conditioning) {
            need((pfx + "gamma_pass").c_str(), {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
            need((pfx + "gamma_rem").c_str(), {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
            need((pfx + "dkappa_pass").c_str(), {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
            need((pfx + "dkappa_rem").c_str(), {static_cast<std::uint64_t>(slots), static_cast<std::uint64_t>(hc)});
        }
    }
}

const std::vector<float>& LoopedQwen4Adapter::f32(
    std::string_view name, std::initializer_list<std::uint64_t> expect_shape) const {
    auto cache_it = f32_cache_.find(name);
    if (cache_it != f32_cache_.end()) {
        if (expect_shape.size() != 0) {
            // shape was validated at first materialization
        }
        return cache_it->second;
    }
    const TensorView* view = nullptr;
    for (const auto& t : tensors_) {
        if (t.name == name) {
            view = &t;
            break;
        }
    }
    if (view == nullptr)
        throw std::runtime_error("looped_qwen4: missing tensor " + std::string(name));
    if (expect_shape.size() != 0) {
        if (view->shape.size() != expect_shape.size())
            throw std::runtime_error("looped_qwen4: rank mismatch for " + std::string(name));
        std::size_t i = 0;
        for (auto d : expect_shape) {
            if (view->shape[i++] != d)
                throw std::runtime_error("looped_qwen4: shape mismatch for " + std::string(name) +
                                         " (expected dim " + std::to_string(d) + ")");
        }
    }
    auto [it, inserted] = f32_cache_.emplace(std::string(name), tensor_to_f32(*view));
    (void)inserted;
    return it->second;
}

FoldedPassGates LoopedQwen4Adapter::fold_pass_gates(int p, int passes) const {
    const auto [pi, ri] = config_.pass_slots(p, passes);
    const int hc = config_.hc_hidden();
    FoldedPassGates gates;
    auto fold = [&](const std::vector<float>& base, const std::vector<float>& pass,
                    const std::vector<float>& rem) {
        std::vector<float> out(hc);
        for (int i = 0; i < hc; ++i)
            out[i] = base[i] + pass[static_cast<std::size_t>(pi) * hc + i] +
                     rem[static_cast<std::size_t>(ri) * hc + i];
        return out;
    };
    const auto& gs = fold(f32("workspace_entry.g_state_base"),
                          f32("workspace_entry.g_state_pass"), f32("workspace_entry.g_state_rem"));
    const auto& gm = fold(f32("workspace_entry.g_mix_base"), f32("workspace_entry.g_mix_pass"),
                          f32("workspace_entry.g_mix_rem"));
    gates.gs_tanh.resize(hc);
    gates.gm_tanh.resize(hc);
    for (int i = 0; i < hc; ++i) {
        gates.gs_tanh[i] = std::tanh(gs[i]);
        gates.gm_tanh[i] = config_.delta_rms_match ? std::tanh(gm[i]) : gm[i];
    }
    const auto offsets = config_.mixer_core_offsets();
    gates.mixer_gamma.resize(offsets.size());
    gates.mixer_one_plus_dk.resize(offsets.size());
    for (int slot = 0; slot < static_cast<int>(offsets.size()); ++slot) {
        const std::string pfx = "core_steps." + std::to_string(offsets[slot]) + ".mixer.";
        const auto& g = fold(f32(pfx + "gamma"), f32(pfx + "gamma_pass"), f32(pfx + "gamma_rem"));
        const auto& dk = fold(f32(pfx + "delta_kappa"), f32(pfx + "dkappa_pass"),
                              f32(pfx + "dkappa_rem"));
        gates.mixer_gamma[slot].resize(hc);
        gates.mixer_one_plus_dk[slot].resize(hc);
        for (int i = 0; i < hc; ++i) {
            const float g_act = config_.delta_rms_match ? std::tanh(g[i]) : g[i];
            const float dk_act = config_.delta_rms_match ? std::tanh(dk[i]) : dk[i];
            gates.mixer_gamma[slot][i] = g_act;
            gates.mixer_one_plus_dk[slot][i] = 1.0f + dk_act;
        }
    }
    return gates;
}

// ---------------------------------------------------------------------------
// FP32 CPU reference math
// ---------------------------------------------------------------------------

void LoopedQwen4Adapter::grouped_rms_norm_f32(const float* x,
                                              const float* weight,
                                              float* y,
                                              int rows,
                                              int hc_count,
                                              int hidden_size,
                                              float eps) {
    const int total = hc_count * hidden_size;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < hc_count; ++g) {
            const float* xg = x + static_cast<std::size_t>(r) * total +
                              static_cast<std::size_t>(g) * hidden_size;
            double ms = 0.0;
            for (int i = 0; i < hidden_size; ++i) ms += static_cast<double>(xg[i]) * xg[i];
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ms / hidden_size) + eps);
            float* yg = y + static_cast<std::size_t>(r) * total + static_cast<std::size_t>(g) * hidden_size;
            for (int i = 0; i < hidden_size; ++i)
                yg[i] = xg[i] * inv_rms * weight[g * hidden_size + i];
        }
    }
}

void LoopedQwen4Adapter::rms_per_stream_f32(const float* x,
                                            float* out,
                                            int rows,
                                            int hc_count,
                                            int hidden_size,
                                            float eps) {
    const int total = hc_count * hidden_size;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < hc_count; ++g) {
            const float* xg = x + static_cast<std::size_t>(r) * total +
                              static_cast<std::size_t>(g) * hidden_size;
            double ms = 0.0;
            for (int i = 0; i < hidden_size; ++i) ms += static_cast<double>(xg[i]) * xg[i];
            const float rms = std::sqrt(static_cast<float>(ms / hidden_size) + eps);
            float* og = out + static_cast<std::size_t>(r) * total + static_cast<std::size_t>(g) * hidden_size;
            for (int i = 0; i < hidden_size; ++i) og[i] = rms;
        }
    }
}

void LoopedQwen4Adapter::rms_match_per_stream_f32(const float* src,
                                                  const float* ref,
                                                  float* out,
                                                  int rows,
                                                  int hc_count,
                                                  int hidden_size,
                                                  float eps) {
    const int total = hc_count * hidden_size;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < hc_count; ++g) {
            const std::size_t base =
                static_cast<std::size_t>(r) * total + static_cast<std::size_t>(g) * hidden_size;
            double ms_s = 0.0, ms_r = 0.0;
            for (int i = 0; i < hidden_size; ++i) {
                ms_s += static_cast<double>(src[base + i]) * src[base + i];
                ms_r += static_cast<double>(ref[base + i]) * ref[base + i];
            }
            const float scale = std::sqrt(static_cast<float>(ms_r / hidden_size) + eps) /
                                std::sqrt(static_cast<float>(ms_s / hidden_size) + eps);
            for (int i = 0; i < hidden_size; ++i) out[base + i] = src[base + i] * scale;
        }
    }
}

void LoopedQwen4Adapter::workspace_entry_f32(const float* anchor,
                                             const float* s_prev,
                                             int rows,
                                             int p,
                                             int passes,
                                             float* out) const {
    const int hc = config_.hc_count;
    const int hidden = config_.hidden_size;
    const int total = hc * hidden;
    const int rank = config_.entry_rank;
    const float eps = 1e-6f;
    const auto gates = fold_pass_gates(p, passes);
    const auto& norm_s_w = f32("workspace_entry.norm_s.weight");
    const auto& norm_a_w = f32("workspace_entry.norm_a.weight");
    const auto& entry_a = f32("workspace_entry.entry_a");  // [rank, 2*total]
    const auto& entry_b = f32("workspace_entry.entry_b");  // [total, rank]
    std::vector<float> ns(static_cast<std::size_t>(rows) * total);
    std::vector<float> na(static_cast<std::size_t>(rows) * total);
    std::vector<float> rms_af(static_cast<std::size_t>(rows) * total);
    grouped_rms_norm_f32(s_prev, norm_s_w.data(), ns.data(), rows, hc, hidden, eps);
    grouped_rms_norm_f32(anchor, norm_a_w.data(), na.data(), rows, hc, hidden, eps);
    rms_per_stream_f32(anchor, rms_af.data(), rows, hc, hidden, eps);
    // delta = [ns, na] @ entry_a^T @ entry_b^T, computed in fp64 accumulation via fp32 GEMM loops.
    std::vector<float> cat(static_cast<std::size_t>(rows) * 2 * total);
    for (int r = 0; r < rows; ++r) {
        std::copy_n(ns.begin() + static_cast<std::size_t>(r) * total, total,
                    cat.begin() + static_cast<std::size_t>(r) * 2 * total);
        std::copy_n(na.begin() + static_cast<std::size_t>(r) * total, total,
                    cat.begin() + static_cast<std::size_t>(r) * 2 * total + total);
    }
    std::vector<float> delta(static_cast<std::size_t>(rows) * total, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* crow = cat.data() + static_cast<std::size_t>(r) * 2 * total;
        for (int k = 0; k < rank; ++k) {
            double acc = 0.0;
            for (int i = 0; i < 2 * total; ++i) acc += static_cast<double>(crow[i]) * entry_a[static_cast<std::size_t>(k) * 2 * total + i];
            const float mid = static_cast<float>(acc);
            for (int j = 0; j < total; ++j)
                delta[static_cast<std::size_t>(r) * total + j] += mid * entry_b[static_cast<std::size_t>(j) * rank + k];
        }
    }
    std::vector<float> delta_matched(static_cast<std::size_t>(rows) * total);
    if (config_.delta_rms_match)
        rms_match_per_stream_f32(delta.data(), anchor, delta_matched.data(), rows, hc, hidden, eps);
    else
        delta_matched = delta;
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < hc; ++g) {
            const std::size_t base =
                static_cast<std::size_t>(r) * total + static_cast<std::size_t>(g) * hidden;
            const int gidx = g * hidden;  // gate vectors are per-channel, not per-row
            for (int i = 0; i < hidden; ++i) {
                const float s_hat = ns[base + i] * rms_af[base + i];
                out[base + i] = anchor[base + i] + gates.gs_tanh[gidx + i] * (s_hat - anchor[base + i]) +
                                gates.gm_tanh[gidx + i] * delta_matched[base + i];
            }
        }
    }
}

void LoopedQwen4Adapter::cross_pass_mixer_f32(int mixer_slot,
                                              const float* x,
                                              const float* m_prev,
                                              int rows,
                                              int p,
                                              int passes,
                                              float* out) const {
    const int hc = config_.hc_count;
    const int hidden = config_.hidden_size;
    const int total = hc * hidden;
    const int rank = config_.mixer_rank;
    const float eps = 1e-6f;
    const auto offsets = config_.mixer_core_offsets();
    if (mixer_slot < 0 || mixer_slot >= static_cast<int>(offsets.size()))
        throw std::runtime_error("looped_qwen4: mixer slot out of range");
    const std::string pfx = "core_steps." + std::to_string(offsets[mixer_slot]) + ".mixer.";
    const auto gates = fold_pass_gates(p, passes);
    const auto& norm_w = f32(pfx + "norm.weight");
    const auto& mix_a = f32(pfx + "mix_a");  // [rank, total]
    const auto& mix_b = f32(pfx + "mix_b");  // [total, rank]
    std::vector<float> u(static_cast<std::size_t>(rows) * total);
    grouped_rms_norm_f32(m_prev, norm_w.data(), u.data(), rows, hc, hidden, eps);
    std::vector<float> delta(static_cast<std::size_t>(rows) * total, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* urow = u.data() + static_cast<std::size_t>(r) * total;
        for (int k = 0; k < rank; ++k) {
            double acc = 0.0;
            for (int i = 0; i < total; ++i)
                acc += static_cast<double>(urow[i]) * mix_a[static_cast<std::size_t>(k) * total + i];
            const float mid = static_cast<float>(acc);
            for (int j = 0; j < total; ++j)
                delta[static_cast<std::size_t>(r) * total + j] += mid * mix_b[static_cast<std::size_t>(j) * rank + k];
        }
    }
    std::vector<float> delta_matched(static_cast<std::size_t>(rows) * total);
    if (config_.delta_rms_match)
        rms_match_per_stream_f32(delta.data(), x, delta_matched.data(), rows, hc, hidden, eps);
    else
        delta_matched = delta;
    const auto& gamma = gates.mixer_gamma[mixer_slot];
    const auto& one_plus_dk = gates.mixer_one_plus_dk[mixer_slot];
    const std::size_t n = static_cast<std::size_t>(rows) * total;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t g = i % static_cast<std::size_t>(total);  // per-channel gates
        out[i] = one_plus_dk[g] * x[i] + gamma[g] * delta_matched[i];
    }
}

void LoopedQwen4Adapter::loop_cd_hidden_f32(const float* final,
                                            const float* ref,
                                            int rows,
                                            double omega,
                                            float* out) const {
    const int hc = config_.hc_count;
    const int hidden = config_.hidden_size;
    const int total = hc * hidden;
    const float eps = 1e-6f;
    if (omega == 0.0) {
        std::copy_n(final, static_cast<std::size_t>(rows) * total, out);
        return;
    }
    std::vector<float> ext(static_cast<std::size_t>(rows) * total);
    for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * total; ++i)
        ext[i] = static_cast<float>(static_cast<double>(final[i]) +
                                    omega * (static_cast<double>(final[i]) - ref[i]));
    if (!config_.loop_cd_rms_match) {
        std::copy(ext.begin(), ext.end(), out);
        return;
    }
    if (config_.loop_cd_rms_mode == "per_stream") {
        rms_match_per_stream_f32(ext.data(), final, out, rows, hc, hidden, eps);
    } else {
        // global per-token RMS match
        for (int r = 0; r < rows; ++r) {
            const std::size_t base = static_cast<std::size_t>(r) * total;
            double ms_e = 0.0, ms_f = 0.0;
            for (int i = 0; i < total; ++i) {
                ms_e += static_cast<double>(ext[base + i]) * ext[base + i];
                ms_f += static_cast<double>(final[base + i]) * final[base + i];
            }
            const float scale = std::sqrt(static_cast<float>(ms_f / total) + eps) /
                                std::sqrt(static_cast<float>(ms_e / total) + eps);
            for (int i = 0; i < total; ++i) out[base + i] = ext[base + i] * scale;
        }
    }
}

// ---------------------------------------------------------------------------
// LoopedQwen4Schedule
// ---------------------------------------------------------------------------

LoopedQwen4Schedule LoopedQwen4Schedule::plan(const LoopedQwen4LoopConfig& config, int requested_passes) {
    LoopedQwen4Schedule sched;
    int requested = requested_passes < 1 ? 1 : requested_passes;
    sched.passes = config.effective_passes(requested);
    sched.clamped = requested > config.max_trained_passes;
    sched.apply_loop_cd = sched.passes > 1 && config.loop_cd_omega != 0.0;
    sched.loop_cd_omega = config.loop_cd_omega;
    const auto offsets = config.mixer_core_offsets();
    for (int p = 1; p < sched.passes; ++p) {
        sched.entry_passes.push_back(p);
        auto [pi, ri] = config.pass_slots(p, sched.passes);
        std::vector<MixerCall> calls;
        calls.reserve(offsets.size());
        for (int off : offsets) calls.push_back(MixerCall{off, pi, ri});
        sched.mixer_calls_per_pass.push_back(std::move(calls));
    }
    return sched;
}

// ---------------------------------------------------------------------------
// LoopedPassStateRegistry (HUAM ownership of per-pass recurrent state)
// ---------------------------------------------------------------------------

LoopedPassStateRegistry::LoopedPassStateRegistry(Config config) : config_(std::move(config)) {
    if (config_.bytes_per_pass_state == 0)
        throw std::runtime_error("looped_qwen4: bytes_per_pass_state must be > 0");
    const std::uint32_t capacity = static_cast<std::uint32_t>(config_.max_passes) *
                                   static_cast<std::uint32_t>(std::max<std::size_t>(1, config_.max_sequences));
    huam::PoolDescriptor desc;
    desc.pool_id = 1;
    desc.location = huam::DeviceLocation{huam::MemoryTier::GpuDevice, 0};
    desc.slot_byte_size = config_.bytes_per_pass_state;
    desc.capacity = capacity;
    desc.granularity = huam::ResourceGranularity::bytes(static_cast<std::uint32_t>(config_.bytes_per_pass_state));
    desc.backend_tag = kPassStateFormatTag;
    pool_ = std::make_shared<huam::SlotResourcePool>(desc);
    huam::PoolId pool_id = 0;
    if (manager_.register_pool(pool_, pool_id) != huam::Status::Ok || pool_id != 1)
        throw std::runtime_error("looped_qwen4: failed to register pass-state pool");
    sequences_.resize(std::max<std::size_t>(1, config_.max_sequences));
}

bool LoopedPassStateRegistry::create_sequence(std::uint64_t sequence_id, int passes) {
    if (sequence_id >= sequences_.size()) return false;
    if (passes < 1 || passes > config_.max_passes) return false;
    auto& entry = sequences_[sequence_id];
    if (!entry.passes.empty()) return false;  // already created
    entry.passes.reserve(passes);
    std::size_t bytes = 0;
    for (int p = 0; p < passes; ++p) {
        huam::AllocateRequest req;
        req.domain.namespace_id = kLoopedNamespace;
        req.domain.format_tag = kPassStateFormatTag;
        req.domain.topology_tag = sequence_id;
        req.domain.aux_tag = static_cast<std::uint64_t>(p);  // pass index in the domain
        req.block_granularity = huam::ResourceGranularity::bytes(
            static_cast<std::uint32_t>(config_.bytes_per_pass_state));
        huam::ResourceRequest res;
        res.pool_id = 1;
        res.role_tag = static_cast<std::uint32_t>(p);
        res.subresource_index = static_cast<std::uint32_t>(sequence_id);
        huam::ResourceRequest res_arr[1] = {res};
        req.resources = std::span<const huam::ResourceRequest>(res_arr, 1);
        auto result = manager_.allocate(req);
        if (result.status != huam::Status::Ok) {
            // roll back partial allocation
            for (auto h : entry.passes) manager_.release(h);
            manager_.reclaim_ready_blocks();
            entry.passes.clear();
            entry.bytes = 0;
            return false;
        }
        entry.passes.push_back(result.handle);
        bytes += config_.bytes_per_pass_state;
    }
    entry.bytes = bytes;
    return true;
}

bool LoopedPassStateRegistry::release_sequence(std::uint64_t sequence_id) {
    if (sequence_id >= sequences_.size()) return false;
    auto& entry = sequences_[sequence_id];
    if (entry.passes.empty()) return false;
    for (auto h : entry.passes) manager_.release(h);
    manager_.reclaim_ready_blocks();
    entry.passes.clear();
    entry.bytes = 0;
    return true;
}

huam::BlockHandle LoopedPassStateRegistry::pass_handle(std::uint64_t sequence_id, int pass) const {
    if (sequence_id >= sequences_.size()) return huam::BlockHandle{};
    const auto& entry = sequences_[sequence_id];
    if (pass < 0 || pass >= static_cast<int>(entry.passes.size())) return huam::BlockHandle{};
    return entry.passes[pass];
}

std::size_t LoopedPassStateRegistry::accounted_bytes(std::uint64_t sequence_id) const noexcept {
    if (sequence_id >= sequences_.size()) return 0;
    return sequences_[sequence_id].bytes;
}

int LoopedPassStateRegistry::sequence_count() const noexcept {
    int n = 0;
    for (const auto& e : sequences_)
        if (!e.passes.empty()) ++n;
    return n;
}

}  // namespace homeengine::looped
