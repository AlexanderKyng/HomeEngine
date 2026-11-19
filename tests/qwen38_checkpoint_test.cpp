#include "homeengine/qwen38_checkpoint.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t start = 0;
    std::uint64_t end = 0;
    bool mul1 = false;
};

class Fixture {
public:
    Fixture() {
        root_ = std::filesystem::temp_directory_path() /
            ("homeengine-qwen38-checkpoint-test-" + std::to_string(::getpid()) + "-" +
             std::to_string(counter_++));
        std::filesystem::create_directories(root_);
    }

    ~Fixture() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    const std::filesystem::path& root() const { return root_; }

    void add(std::string name, std::string dtype, std::vector<std::uint64_t> shape,
             bool mul1 = false) {
        specs_.push_back({std::move(name), std::move(dtype), std::move(shape), 0, 0, mul1});
    }

    void add_exl3(const std::string& base, int k, int n, int tile_width = 96) {
        add(base + ".trellis", "I16", {static_cast<std::uint64_t>(k / 16),
            static_cast<std::uint64_t>(n / 16), static_cast<std::uint64_t>(tile_width)});
        add(base + ".suh", "F16", {static_cast<std::uint64_t>(k)});
        add(base + ".svh", "F16", {static_cast<std::uint64_t>(n)});
        add(base + ".mul1", "I32", {}, true);
    }

    void write(std::string config) {
        std::uint64_t cursor = 0;
        for (auto& spec : specs_) {
            spec.start = cursor;
            const std::uint64_t elements = std::accumulate(spec.shape.begin(), spec.shape.end(),
                std::uint64_t{1}, std::multiplies<>());
            const std::uint64_t width = spec.dtype == "I32" ? 4 : 2;
            spec.end = spec.start + elements * width;
            cursor = spec.end;
        }

        std::string header = "{";
        for (std::size_t i = 0; i < specs_.size(); ++i) {
            const auto& spec = specs_[i];
            if (i != 0) header += ',';
            header += quote(spec.name) + ":{\"dtype\":" + quote(spec.dtype) + ",\"shape\":[";
            for (std::size_t d = 0; d < spec.shape.size(); ++d) {
                if (d != 0) header += ',';
                header += std::to_string(spec.shape[d]);
            }
            header += "],\"data_offsets\":[" + std::to_string(spec.start) + "," +
                      std::to_string(spec.end) + "]}";
        }
        header += '}';

        const auto shard = root_ / "model-00001-of-00001.safetensors";
        {
            std::ofstream file(shard, std::ios::binary);
            const auto header_size = static_cast<std::uint64_t>(header.size());
            for (int i = 0; i < 8; ++i) file.put(static_cast<char>((header_size >> (i * 8)) & 0xff));
            file.write(header.data(), static_cast<std::streamsize>(header.size()));
        }
        std::filesystem::resize_file(shard, 8 + header.size() + cursor);
        {
            std::fstream file(shard, std::ios::binary | std::ios::in | std::ios::out);
            for (const auto& spec : specs_) {
                if (!spec.mul1) continue;
                file.seekp(static_cast<std::streamoff>(8 + header.size() + spec.start));
                constexpr std::uint32_t value = 0x83dcd12du;
                for (int i = 0; i < 4; ++i) file.put(static_cast<char>((value >> (i * 8)) & 0xff));
            }
        }

        std::ofstream(root_ / "config.json") << config;
        std::ofstream index(root_ / "model.safetensors.index.json");
        index << "{\"weight_map\":{";
        for (std::size_t i = 0; i < specs_.size(); ++i) {
            if (i != 0) index << ',';
            index << quote(specs_[i].name) << ":\"model-00001-of-00001.safetensors\"";
        }
        index << "}}";
    }

private:
    static std::string quote(const std::string& value) {
        std::string out = "\"";
        for (const char c : value) {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
        return out + '"';
    }

    inline static int counter_ = 0;
    std::filesystem::path root_;
    std::vector<TensorSpec> specs_;
};

std::string config_json(bool flash_next, bool malformed = false) {
    const int hidden = flash_next ? 2560 : 5120;
    const int layers = flash_next ? 48 : 64;
    const int intermediate = flash_next ? 640 : 17408;
    const int kv_heads = flash_next ? 2 : 4;
    const char* top_type = flash_next ? "qwen4_exp" : "qwen3_5";
    const char* text_type = flash_next ? "qwen4_exp_text" : "qwen3_5_text";
    const char* architecture = flash_next ? "Qwen4ExpForConditionalGeneration"
                                          : "Qwen3_5ForConditionalGeneration";
    std::string pattern = "[";
    for (int i = 0; i < layers; ++i) {
        if (i != 0) pattern += ',';
        pattern += (i % 4 == 3) ? "\"full_attention\"" : "\"linear_attention\"";
    }
    pattern += ']';
    std::string config = "{\"model_type\":\"" + std::string(top_type) +
        "\",\"architectures\":[\"" + architecture + "\"],\"tie_word_embeddings\":false,\"text_config\":{\"model_type\":\"" +
        text_type + "\",\"hidden_size\":" + std::to_string(hidden) +
        (flash_next ? ",\"moe_intermediate_size\":" : ",\"intermediate_size\":") + std::to_string(intermediate) +
        ",\"vocab_size\":248320,\"num_hidden_layers\":" + std::to_string(layers) +
        ",\"num_attention_heads\":24,\"num_key_value_heads\":" + std::to_string(kv_heads) +
        ",\"head_dim\":256,\"linear_num_key_heads\":16,\"linear_key_head_dim\":128,\"linear_num_value_heads\":48,\"linear_value_head_dim\":128,\"linear_conv_kernel_dim\":4,\"full_attention_interval\":4,\"rms_norm_eps\":1e-6,\"layer_types\":" + pattern + "}}";
    if (malformed) config.pop_back();
    return config;
}

void add_dense_27b(Fixture& fixture) {
    fixture.add("model.language_model.embed_tokens.weight", "BF16", {248320, 5120});
    fixture.add("model.language_model.norm.weight", "BF16", {5120});
    fixture.add_exl3("lm_head", 5120, 248320, 112);
    for (int layer = 0; layer < 64; ++layer) {
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        fixture.add(prefix + "input_layernorm.weight", "BF16", {5120});
        fixture.add(prefix + "post_attention_layernorm.weight", "BF16", {5120});
        if (layer % 4 != 3) {
            fixture.add_exl3(prefix + "linear_attn.in_proj_qkv", 5120, 10240);
            fixture.add_exl3(prefix + "linear_attn.in_proj_z", 5120, 6144);
            fixture.add_exl3(prefix + "linear_attn.out_proj", 6144, 5120);
            fixture.add(prefix + "linear_attn.in_proj_a.weight", "F16", {48, 5120});
            fixture.add(prefix + "linear_attn.in_proj_b.weight", "F16", {48, 5120});
            fixture.add(prefix + "linear_attn.conv1d.weight", "BF16", {10240, 1, 4});
            fixture.add(prefix + "linear_attn.A_log", "BF16", {48});
            fixture.add(prefix + "linear_attn.dt_bias", "BF16", {48});
            fixture.add(prefix + "linear_attn.norm.weight", "BF16", {128});
        } else {
            fixture.add_exl3(prefix + "self_attn.q_proj", 5120, 12288);
            fixture.add_exl3(prefix + "self_attn.k_proj", 5120, 1024);
            fixture.add_exl3(prefix + "self_attn.v_proj", 5120, 1024);
            fixture.add_exl3(prefix + "self_attn.o_proj", 6144, 5120);
            fixture.add(prefix + "self_attn.q_norm.weight", "BF16", {256});
            fixture.add(prefix + "self_attn.k_norm.weight", "BF16", {256});
        }
        fixture.add_exl3(prefix + "mlp.gate_proj", 5120, 17408, layer == 0 ? 80 : 96);
        fixture.add_exl3(prefix + "mlp.up_proj", 5120, 17408, layer == 0 ? 32 : 96);
        fixture.add_exl3(prefix + "mlp.down_proj", 17408, 5120);
    }
}

void test_27b_detection_and_layout() {
    Fixture fixture;
    add_dense_27b(fixture);
    fixture.write(config_json(false));
    const auto info = homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
    if (info.family != homeengine::runtime::Qwen38ModelFamily::Qwen38_27B ||
        info.hidden_size != 5120 || info.num_hidden_layers != 64 ||
        info.layer_kinds.size() != 64 ||
        std::count(info.layer_kinds.begin(), info.layer_kinds.end(),
                   homeengine::runtime::Qwen38CheckpointLayerKind::Gdn) != 48 ||
        std::count(info.layer_kinds.begin(), info.layer_kinds.end(),
                   homeengine::runtime::Qwen38CheckpointLayerKind::FullAttention) != 16) {
        throw std::runtime_error("27B checkpoint detection returned unexpected architecture info");
    }
}

void test_flash_next_detection() {
    Fixture fixture;
    fixture.add("model.language_model.embed_tokens.weight", "BF16", {248320, 2560});
    fixture.add("model.language_model.layers.1.ple.key_proj.weight", "F16", {10240, 2560});
    fixture.add("model.language_model.layers.1.ple.value_proj.weight", "F16", {2560, 2560});
    fixture.add("model.language_model.hyper_connection_mixer.hc_norm.weight", "F16", {10240});
    fixture.write(config_json(true));
    const auto info = homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
    if (info.family != homeengine::runtime::Qwen38ModelFamily::Qwen38FlashNext ||
        info.hidden_size != 2560 || info.num_hidden_layers != 48) {
        throw std::runtime_error("Flash-Next checkpoint detection returned unexpected architecture info");
    }
}

void test_malformed_config_rejected() {
    Fixture fixture;
    fixture.write(config_json(false, true));
    bool rejected = false;
    try {
        (void)homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
    } catch (const std::exception&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("malformed config.json was accepted");
}

void test_family_key_mismatch_rejected() {
    Fixture fixture;
    fixture.add("model.language_model.embed_tokens.weight", "BF16", {248320, 5120});
    fixture.add("model.language_model.layers.1.ple.key_proj.weight", "F16", {20480, 5120});
    fixture.add("model.language_model.layers.1.ple.value_proj.weight", "F16", {5120, 5120});
    fixture.add("model.language_model.hyper_connection_mixer.hc_norm.weight", "F16", {20480});
    fixture.write(config_json(false));
    bool rejected = false;
    try {
        (void)homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
    } catch (const std::exception&) {
        rejected = true;
    }
    if (!rejected) throw std::runtime_error("Qwen3.8-27B config with Flash-Next key signature was accepted");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            const auto info = homeengine::runtime::inspect_qwen38_checkpoint(argv[1]);
            std::cout << "QWEN38_CHECKPOINT_FAMILY="
                      << (info.family == homeengine::runtime::Qwen38ModelFamily::Qwen38_27B
                              ? "Qwen3.8-27B" : "Qwen3.8-Flash-Next")
                      << " hidden_size=" << info.hidden_size
                      << " layers=" << info.num_hidden_layers << '\n';
            return 0;
        }
        test_27b_detection_and_layout();
        test_flash_next_detection();
        test_malformed_config_rejected();
        test_family_key_mismatch_rejected();
        std::cout << "QWEN38_CHECKPOINT_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "QWEN38_CHECKPOINT_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
