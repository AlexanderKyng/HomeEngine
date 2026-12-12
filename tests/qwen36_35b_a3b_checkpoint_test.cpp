#include "homeengine/qwen38_checkpoint.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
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
            ("homeengine-qwen36-checkpoint-test-" + std::to_string(::getpid()) + "-" +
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

    bool replace_shape(const std::string& name, std::vector<std::uint64_t> new_shape) {
        for (auto& spec : specs_) {
            if (spec.name == name) {
                spec.shape = std::move(new_shape);
                return true;
            }
        }
        return false;
    }

    bool remove_tensor(const std::string& name) {
        const auto prev = specs_.size();
        specs_.erase(std::remove_if(specs_.begin(), specs_.end(),
                                    [&](const TensorSpec& s) { return s.name == name; }),
                     specs_.end());
        return specs_.size() != prev;
    }

    void write(const std::string* config, bool write_index = true,
               const std::vector<std::string>& extra_missing_shards = {}) {
        // Lay out tiny mul1 scalars contiguously at offset 0 so sparse resize_file
        // touches minimal physical tmpfs pages even for 120K+ EXL3 tensors.
        std::uint64_t cursor = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (auto& spec : specs_) {
                if ((pass == 0) != spec.mul1) continue;
                spec.start = cursor;
                const std::uint64_t elements = std::accumulate(
                    spec.shape.begin(), spec.shape.end(), std::uint64_t{1}, std::multiplies<>());
                const std::uint64_t width = spec.dtype == "I32" ? 4 : 2;
                spec.end = spec.start + elements * width;
                cursor = spec.end;
            }
        }

        std::string header;
        header.reserve(specs_.size() * 96);
        header.push_back('{');
        for (std::size_t i = 0; i < specs_.size(); ++i) {
            const auto& spec = specs_[i];
            if (i != 0) header.push_back(',');
            header += quote(spec.name) + ":{\"dtype\":" + quote(spec.dtype) + ",\"shape\":[";
            for (std::size_t d = 0; d < spec.shape.size(); ++d) {
                if (d != 0) header.push_back(',');
                header += std::to_string(spec.shape[d]);
            }
            header += "],\"data_offsets\":[" + std::to_string(spec.start) + "," +
                      std::to_string(spec.end) + "]}";
        }
        header.push_back('}');

        const std::string present_shard_name = extra_missing_shards.empty()
            ? "model-00001-of-00001.safetensors"
            : "model-00002-of-00002.safetensors";
        const auto shard = root_ / present_shard_name;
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

        if (config != nullptr) {
            std::ofstream(root_ / "config.json") << *config;
        }
        if (write_index) {
            std::ofstream index(root_ / "model.safetensors.index.json");
            index << "{\"weight_map\":{";
            bool first = true;
            for (const auto& spec : specs_) {
                if (!first) index << ',';
                first = false;
                index << quote(spec.name) << ':' << quote(present_shard_name);
            }
            for (std::size_t i = 0; i < extra_missing_shards.size(); ++i) {
                if (!first) index << ',';
                first = false;
                index << quote("missing.placeholder." + std::to_string(i)) << ':'
                      << quote(extra_missing_shards[i]);
            }
            index << "}}";
        }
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

struct Qwen36ConfigOptions {
    int hidden_size = 2048;
    int vocab_size = 248320;
    int num_hidden_layers = 40;
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;
    int full_attention_interval = 4;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool swap_alternation = false;
};

std::string make_qwen36_config(const Qwen36ConfigOptions& opts = {}) {
    std::string pattern = "[";
    for (int i = 0; i < opts.num_hidden_layers; ++i) {
        if (i != 0) pattern += ',';
        const bool is_full = opts.swap_alternation ? (i % 4 == 0) : (i % 4 == 3);
        pattern += is_full ? "\"full_attention\"" : "\"linear_attention\"";
    }
    pattern += ']';
    return std::string("{\"model_type\":\"qwen3_5_moe\",") +
        "\"architectures\":[\"Qwen3_5MoeForConditionalGeneration\"]," +
        "\"tie_word_embeddings\":false," +
        "\"text_config\":{\"model_type\":\"qwen3_5_moe_text\"," +
        "\"hidden_size\":" + std::to_string(opts.hidden_size) +
        ",\"vocab_size\":" + std::to_string(opts.vocab_size) +
        ",\"num_hidden_layers\":" + std::to_string(opts.num_hidden_layers) +
        ",\"num_attention_heads\":" + std::to_string(opts.num_attention_heads) +
        ",\"num_key_value_heads\":" + std::to_string(opts.num_key_value_heads) +
        ",\"head_dim\":" + std::to_string(opts.head_dim) +
        ",\"linear_num_key_heads\":" + std::to_string(opts.linear_num_key_heads) +
        ",\"linear_key_head_dim\":" + std::to_string(opts.linear_key_head_dim) +
        ",\"linear_num_value_heads\":" + std::to_string(opts.linear_num_value_heads) +
        ",\"linear_value_head_dim\":" + std::to_string(opts.linear_value_head_dim) +
        ",\"linear_conv_kernel_dim\":" + std::to_string(opts.linear_conv_kernel_dim) +
        ",\"full_attention_interval\":" + std::to_string(opts.full_attention_interval) +
        ",\"num_experts\":" + std::to_string(opts.num_experts) +
        ",\"num_experts_per_tok\":" + std::to_string(opts.num_experts_per_tok) +
        ",\"moe_intermediate_size\":" + std::to_string(opts.moe_intermediate_size) +
        ",\"shared_expert_intermediate_size\":" + std::to_string(opts.shared_expert_intermediate_size) +
        ",\"rms_norm_eps\":1e-6,\"layer_types\":" + pattern + "}}";
}

void add_qwen36_tensors(Fixture& fixture, bool exl3) {
    fixture.add("model.language_model.embed_tokens.weight", "BF16", {248320, 2048});
    fixture.add("model.language_model.norm.weight", "BF16", {2048});
    if (exl3) {
        fixture.add_exl3("lm_head", 2048, 248320, 96);
    } else {
        fixture.add("lm_head.weight", "BF16", {248320, 2048});
    }

    for (int layer = 0; layer < 40; ++layer) {
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".";
        fixture.add(prefix + "input_layernorm.weight", "BF16", {2048});
        fixture.add(prefix + "post_attention_layernorm.weight", "BF16", {2048});

        if (layer % 4 != 3) {
            if (exl3) {
                fixture.add_exl3(prefix + "linear_attn.in_proj_qkv", 2048, 8192);
                fixture.add_exl3(prefix + "linear_attn.in_proj_z", 2048, 4096);
                fixture.add_exl3(prefix + "linear_attn.out_proj", 4096, 2048);
            } else {
                fixture.add(prefix + "linear_attn.in_proj_qkv.weight", "BF16", {8192, 2048});
                fixture.add(prefix + "linear_attn.in_proj_z.weight", "BF16", {4096, 2048});
                fixture.add(prefix + "linear_attn.out_proj.weight", "BF16", {2048, 4096});
            }
            fixture.add(prefix + "linear_attn.in_proj_a.weight", "BF16", {32, 2048});
            fixture.add(prefix + "linear_attn.in_proj_b.weight", "BF16", {32, 2048});
            fixture.add(prefix + "linear_attn.conv1d.weight", "BF16", {8192, 1, 4});
            fixture.add(prefix + "linear_attn.A_log", "BF16", {32});
            fixture.add(prefix + "linear_attn.dt_bias", "BF16", {32});
            fixture.add(prefix + "linear_attn.norm.weight", "BF16", {128});
        } else {
            if (exl3) {
                fixture.add_exl3(prefix + "self_attn.q_proj", 2048, 8192);
                fixture.add_exl3(prefix + "self_attn.k_proj", 2048, 512);
                fixture.add_exl3(prefix + "self_attn.v_proj", 2048, 512);
                fixture.add_exl3(prefix + "self_attn.o_proj", 4096, 2048);
            } else {
                fixture.add(prefix + "self_attn.q_proj.weight", "BF16", {8192, 2048});
                fixture.add(prefix + "self_attn.k_proj.weight", "BF16", {512, 2048});
                fixture.add(prefix + "self_attn.v_proj.weight", "BF16", {512, 2048});
                fixture.add(prefix + "self_attn.o_proj.weight", "BF16", {2048, 4096});
            }
            fixture.add(prefix + "self_attn.q_norm.weight", "BF16", {256});
            fixture.add(prefix + "self_attn.k_norm.weight", "BF16", {256});
        }

        fixture.add(prefix + "mlp.gate.weight", "BF16", {256, 2048});
        fixture.add(prefix + "mlp.shared_expert_gate.weight", "BF16", {1, 2048});
        if (exl3) {
            fixture.add_exl3(prefix + "mlp.shared_expert.gate_proj", 2048, 512);
            fixture.add_exl3(prefix + "mlp.shared_expert.up_proj", 2048, 512);
            fixture.add_exl3(prefix + "mlp.shared_expert.down_proj", 512, 2048);
            for (int e = 0; e < 256; ++e) {
                const auto ep = prefix + "mlp.experts." + std::to_string(e) + ".";
                fixture.add_exl3(ep + "gate_proj", 2048, 512, 56);
                fixture.add_exl3(ep + "up_proj", 2048, 512, 56);
                fixture.add_exl3(ep + "down_proj", 512, 2048, 56);
            }
        } else {
            fixture.add(prefix + "mlp.shared_expert.gate_proj.weight", "BF16", {512, 2048});
            fixture.add(prefix + "mlp.shared_expert.up_proj.weight", "BF16", {512, 2048});
            fixture.add(prefix + "mlp.shared_expert.down_proj.weight", "BF16", {2048, 512});
            fixture.add(prefix + "mlp.experts.gate_up_proj", "BF16", {256, 1024, 2048});
            fixture.add(prefix + "mlp.experts.down_proj", "BF16", {256, 2048, 512});
        }
    }
}

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

void test_valid_bf16_schema() {
    Fixture fixture;
    add_qwen36_tensors(fixture, false);
    const auto cfg = make_qwen36_config();
    fixture.write(&cfg);

    const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
    require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Ready,
            "BF16 Qwen3.6-35B-A3B fixture should be Ready");
    require(probe.family_detected && probe.schema_valid && probe.loadable,
            "BF16 Qwen3.6-35B-A3B flags must be detected/valid/loadable");
    require(!probe.ready_for_inference,
            "Qwen3.6-35B-A3B must not be marked ready_for_inference without runtime integration");
    require(probe.expected_shard_count == 1 && probe.present_shard_count == 1 &&
                probe.missing_files.empty() && probe.validation_errors.empty(),
            "BF16 Qwen3.6-35B-A3B fixture must report 1/1 shards and zero errors");
    require(probe.info.family == homeengine::runtime::Qwen38ModelFamily::Qwen36_35B_A3B,
            "unexpected model family for BF16 fixture");
    require(probe.info.model_type == "qwen3_5_moe", "unexpected model_type");
    require(probe.info.architecture == "Qwen3_5MoeForConditionalGeneration", "unexpected architecture");
    require(probe.info.weight_format == homeengine::runtime::Qwen38WeightFormat::Bf16,
            "BF16 fixture must report Bf16 weight_format");
    require(probe.info.hidden_size == 2048 && probe.info.num_hidden_layers == 40,
            "unexpected hidden_size or layer count");
    require(probe.info.num_experts == 256 && probe.info.num_experts_per_tok == 8 &&
                probe.info.moe_intermediate_size == 512 &&
                probe.info.shared_expert_intermediate_size == 512 &&
                probe.info.has_shared_expert,
            "unexpected MoE metadata");
    require(probe.info.exl3_h128_aligned && probe.info.tp2_compatible,
            "Qwen3.6-35B-A3B must report H128 alignment and TP=2 compatibility");
    require(std::count(probe.info.layer_kinds.begin(), probe.info.layer_kinds.end(),
                       homeengine::runtime::Qwen38CheckpointLayerKind::Gdn) == 30,
            "expected 30 GDN layers");
    require(std::count(probe.info.layer_kinds.begin(), probe.info.layer_kinds.end(),
                       homeengine::runtime::Qwen38CheckpointLayerKind::FullAttention) == 10,
            "expected 10 FullAttention layers");

    const auto info = homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
    require(info.family == homeengine::runtime::Qwen38ModelFamily::Qwen36_35B_A3B,
            "inspect_qwen38_checkpoint returned wrong family");
}

void test_valid_exl3_and_format_separation() {
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, true);
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg);

        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Ready,
                "EXL3 Qwen3.6-35B-A3B fixture should be Ready");
        require(probe.schema_valid && probe.loadable && !probe.ready_for_inference &&
                    probe.missing_files.empty() && probe.validation_errors.empty(),
                "EXL3 Qwen3.6-35B-A3B fixture flags/errors mismatch");
        require(probe.info.weight_format == homeengine::runtime::Qwen38WeightFormat::Exl3,
                "EXL3 fixture must report Exl3 weight_format");
        require(probe.info.exl3_h128_aligned && probe.info.tp2_compatible,
                "EXL3 fixture should report H128 and TP=2 compatibility");
    }

    // Mixing BF16 lm_head with EXL3 experts must be rejected (no conflation of BF16 and EXL3).
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, true);
        fixture.add("lm_head.weight", "BF16", {248320, 2048});
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.schema_valid && !probe.loadable && !probe.ready_for_inference &&
                    !probe.validation_errors.empty(),
                "mixed BF16/EXL3 checkpoint must be rejected as InvalidSchema");
    }
}

void test_invalid_layer_count_and_alternation() {
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        Qwen36ConfigOptions opts;
        opts.num_hidden_layers = 36;
        const auto cfg = make_qwen36_config(opts);
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "wrong layer count (36) must be rejected");
    }
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        Qwen36ConfigOptions opts;
        opts.swap_alternation = true;
        const auto cfg = make_qwen36_config(opts);
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "wrong GDN/FullAttention alternation must be rejected");
    }
}

void test_invalid_gdn_and_attention_dims() {
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        Qwen36ConfigOptions opts;
        opts.linear_num_value_heads = 48;
        const auto cfg = make_qwen36_config(opts);
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "invalid linear_num_value_heads=48 must be rejected");
    }
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        require(fixture.replace_shape("model.language_model.layers.3.self_attn.k_proj.weight",
                                      {1024, 2048}),
                "failed to mutate k_proj shape");
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "invalid FullAttention k_proj shape must be rejected");
    }
}

void test_invalid_moe_and_lm_head() {
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        require(fixture.remove_tensor("model.language_model.layers.0.mlp.shared_expert_gate.weight"),
                "failed to remove shared_expert_gate");
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "missing shared_expert_gate must be rejected");
    }
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        require(fixture.replace_shape("model.language_model.layers.0.mlp.experts.down_proj",
                                      {128, 2048, 512}),
                "failed to mutate experts.down_proj shape");
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "incompatible expert tensor shape must be rejected");
    }
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, true);
        require(fixture.remove_tensor("model.language_model.layers.39.mlp.experts.255.down_proj.trellis"),
                "failed to remove expert 255 trellis");
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "missing EXL3 expert 255 must be rejected");
    }
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        require(fixture.replace_shape("lm_head.weight", {151936, 2048}),
                "failed to mutate lm_head shape");
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg);
        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.loadable,
                "wrong lm_head vocab shape must be rejected");
    }
}

void test_synthetic_incomplete_checkpoint() {
    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        fixture.write(nullptr, true, {"model-00001-of-00002.safetensors"});

        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Incomplete,
                "synthetic incomplete checkpoint must have status Incomplete");
        require(!probe.schema_valid && !probe.loadable && !probe.ready_for_inference,
                "synthetic incomplete checkpoint must not be schema_valid, loadable, or ready_for_inference");
        require(probe.expected_shard_count == 2 && probe.present_shard_count == 1,
                "synthetic incomplete checkpoint must report 1/2 shards");
        require(probe.missing_files ==
                    std::vector<std::string>{"config.json", "model-00001-of-00002.safetensors"},
                "synthetic incomplete checkpoint returned wrong missing_files list");
        require(probe.info.num_experts_per_tok == 0 && probe.info.rms_norm_eps == 0.0f,
                "must not fabricate config-only fields when config.json is absent");

        bool threw = false;
        try {
            (void)homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
        } catch (const std::exception& err) {
            threw = std::string(err.what()).find("model-00001-of-00002.safetensors") != std::string::npos;
        }
        require(threw, "inspect_qwen38_checkpoint must throw with missing shard name");
    }

    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg, true, {"model-00001-of-00002.safetensors"});

        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Incomplete,
                "incomplete checkpoint with config.json must have status Incomplete");
        require(probe.family_detected &&
                    probe.info.family == homeengine::runtime::Qwen38ModelFamily::Qwen36_35B_A3B &&
                    probe.info.weight_format == homeengine::runtime::Qwen38WeightFormat::Bf16,
                "incomplete checkpoint with config.json must still report family and Bf16 format");
        require(probe.info.num_experts_per_tok == 8 && probe.info.rms_norm_eps == 1e-6f,
                "incomplete checkpoint with config.json must populate config fields");
        require(!probe.schema_valid && !probe.loadable && !probe.ready_for_inference,
                "incomplete checkpoint with config.json must not be schema_valid, loadable, or ready_for_inference");
        require(probe.expected_shard_count == 2 && probe.present_shard_count == 1 &&
                    probe.missing_files == std::vector<std::string>{"model-00001-of-00002.safetensors"},
                "incomplete checkpoint with config.json returned wrong shard counts or missing_files");
        require(probe.validation_errors.size() == 1,
                "incomplete checkpoint with valid present shards must have only missing-files error");

        bool threw = false;
        try {
            (void)homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
        } catch (const std::exception& err) {
            const std::string msg = err.what();
            threw = msg.find("config.json") == std::string::npos &&
                    msg.find("model-00001-of-00002.safetensors") != std::string::npos;
        }
        require(threw, "inspect_qwen38_checkpoint must reject incomplete fixture with missing shard");
    }

    {
        Fixture fixture;
        add_qwen36_tensors(fixture, false);
        require(fixture.replace_shape("lm_head.weight", {151936, 2048}),
                "failed to mutate lm_head shape");
        const auto cfg = make_qwen36_config();
        fixture.write(&cfg, true, {"model-00001-of-00002.safetensors"});

        const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema &&
                    !probe.schema_valid && !probe.loadable && !probe.ready_for_inference &&
                    !probe.validation_errors.empty(),
                "incomplete checkpoint with corrupted present shard must be rejected as InvalidSchema");

        bool threw = false;
        try {
            (void)homeengine::runtime::inspect_qwen38_checkpoint(fixture.root());
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "inspect_qwen38_checkpoint must throw on corrupted incomplete checkpoint");
    }
}

void test_official_qwen36_config_shape() {
    Fixture fixture;
    add_qwen36_tensors(fixture, false);
    const std::string official_cfg = R"({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "image_token_id": 248056,
        "model_type": "qwen3_5_moe",
        "text_config": {
            "attention_bias": false,
            "attention_dropout": 0.0,
            "attn_output_gate": true,
            "bos_token_id": 248044,
            "dtype": "bfloat16",
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "head_dim": 256,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "initializer_range": 0.02,
            "layer_types": [
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention",
                "linear_attention","linear_attention","linear_attention","full_attention"
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 262144,
            "model_type": "qwen3_5_moe_text",
            "moe_intermediate_size": 512,
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": false,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_router_logits": false,
            "pad_token_id": null,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "router_aux_loss_coef": 0.001,
            "shared_expert_intermediate_size": 512,
            "tie_word_embeddings": false,
            "use_cache": true,
            "vocab_size": 248320
        },
        "tie_word_embeddings": false,
        "transformers_version": "4.57.1",
        "video_token_id": 248057,
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 27,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "initializer_range": 0.02,
            "intermediate_size": 4304,
            "model_type": "qwen3_5_moe",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
        },
        "vision_end_token_id": 248054,
        "vision_start_token_id": 248053
    })";
    fixture.write(&official_cfg);

    const auto probe = homeengine::runtime::probe_qwen38_checkpoint(fixture.root());
    require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Ready,
            "official Qwen3.6 config shape should be Ready on complete fixture");
    require(probe.family_detected && probe.schema_valid && probe.loadable &&
                !probe.ready_for_inference,
            "official Qwen3.6 config shape flags mismatch");
    require(probe.info.weight_format == homeengine::runtime::Qwen38WeightFormat::Bf16,
            "official Qwen3.6 config shape must detect Bf16");
    require(probe.info.num_experts == 256 && probe.info.num_experts_per_tok == 8 &&
                probe.info.rms_norm_eps == 1e-6f &&
                probe.info.exl3_h128_aligned && probe.info.tp2_compatible,
            "official Qwen3.6 config shape parsed parameters mismatch");
}

const char* status_name(homeengine::runtime::Qwen38CheckpointStatus status) {
    switch (status) {
        case homeengine::runtime::Qwen38CheckpointStatus::Ready: return "Ready";
        case homeengine::runtime::Qwen38CheckpointStatus::Incomplete: return "Incomplete";
        case homeengine::runtime::Qwen38CheckpointStatus::InvalidSchema: return "InvalidSchema";
        case homeengine::runtime::Qwen38CheckpointStatus::UnsupportedModel: return "UnsupportedModel";
    }
    return "Unknown";
}

class ManifestIndexParser {
public:
    explicit ManifestIndexParser(std::string_view input) : input_(input) {}

    std::map<std::string, std::string> parse_weight_map() {
        skip_space();
        expect('{');
        skip_space();
        bool found_weight_map = false;
        std::map<std::string, std::string> weight_map;
        std::set<std::string> top_keys;
        if (!consume('}')) {
            do {
                skip_space();
                auto key = parse_string();
                if (!top_keys.insert(key).second) {
                    throw std::runtime_error("duplicate top-level key in manifest: " + key);
                }
                skip_space();
                expect(':');
                if (key == "weight_map") {
                    found_weight_map = true;
                    weight_map = parse_weight_map_object();
                } else {
                    skip_value();
                }
                skip_space();
            } while (consume(','));
            expect('}');
        }
        skip_space();
        if (pos_ != input_.size()) throw std::runtime_error("trailing data in manifest");
        if (!found_weight_map || weight_map.empty()) {
            throw std::runtime_error("manifest missing non-empty weight_map");
        }
        return weight_map;
    }

private:
    void skip_space() {
        while (pos_ < input_.size() &&
               (input_[pos_] == ' ' || input_[pos_] == '\n' ||
                input_[pos_] == '\r' || input_[pos_] == '\t')) {
            ++pos_;
        }
    }

    bool consume(char c) {
        if (pos_ < input_.size() && input_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    void expect(char c) {
        if (!consume(c)) throw std::runtime_error("unexpected character in manifest JSON");
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) throw std::runtime_error("control character in manifest string");
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ == input_.size()) throw std::runtime_error("truncated escape in manifest string");
            switch (input_[pos_++]) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (input_.size() - pos_ < 4) {
                        throw std::runtime_error("truncated unicode escape in manifest string");
                    }
                    for (int i = 0; i < 4; ++i) {
                        const char h = input_[pos_++];
                        const bool is_hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') ||
                                            (h >= 'A' && h <= 'F');
                        if (!is_hex) throw std::runtime_error("invalid unicode escape in manifest string");
                    }
                    out.push_back('?');
                    break;
                default:
                    throw std::runtime_error("invalid escape in manifest string");
            }
        }
        throw std::runtime_error("unterminated string in manifest JSON");
    }

    std::map<std::string, std::string> parse_weight_map_object() {
        skip_space();
        expect('{');
        skip_space();
        std::map<std::string, std::string> weight_map;
        if (consume('}')) return weight_map;
        do {
            skip_space();
            auto tensor = parse_string();
            skip_space();
            expect(':');
            skip_space();
            auto shard = parse_string();
            if (shard.empty()) {
                throw std::runtime_error("empty shard path in manifest for tensor: " + tensor);
            }
            if (!weight_map.emplace(std::move(tensor), std::move(shard)).second) {
                throw std::runtime_error("duplicate tensor entry in manifest weight_map");
            }
            skip_space();
        } while (consume(','));
        expect('}');
        return weight_map;
    }

    void skip_value() {
        skip_space();
        if (pos_ == input_.size()) throw std::runtime_error("unexpected EOF in manifest JSON");
        const char c = input_[pos_];
        if (c == '"') {
            (void)parse_string();
            return;
        }
        if (consume('{')) {
            skip_space();
            if (consume('}')) return;
            do {
                skip_space();
                (void)parse_string();
                skip_space();
                expect(':');
                skip_value();
                skip_space();
            } while (consume(','));
            expect('}');
            return;
        }
        if (consume('[')) {
            skip_space();
            if (consume(']')) return;
            do {
                skip_value();
                skip_space();
            } while (consume(','));
            expect(']');
            return;
        }
        if (input_.substr(pos_, 4) == "true" || input_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return;
        }
        if (input_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return;
        }
        const std::size_t start = pos_;
        if (consume('-')) {}
        const std::size_t digits_start = pos_;
        while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        if (pos_ == digits_start) throw std::runtime_error("invalid token in manifest JSON");
        if (consume('.')) {
            const std::size_t frac = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
            if (pos_ == frac) throw std::runtime_error("invalid fraction in manifest JSON");
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) ++pos_;
            const std::size_t exp = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
            if (pos_ == exp) throw std::runtime_error("invalid exponent in manifest JSON");
        }
        if (pos_ == start) throw std::runtime_error("invalid number in manifest JSON");
    }

    std::string_view input_;
    std::size_t pos_ = 0;
};

struct LocalManifestExpectation {
    bool has_config = false;
    bool has_index = false;
    std::size_t indexed_tensor_count = 0;
    std::size_t expected_shard_count = 0;
    std::size_t present_shard_count = 0;
    std::vector<std::string> missing_files;
};

LocalManifestExpectation inspect_local_manifest(const std::filesystem::path& dir) {
    LocalManifestExpectation out;
    out.has_config = std::filesystem::exists(dir / "config.json");
    out.has_index = std::filesystem::exists(dir / "model.safetensors.index.json");
    if (!out.has_config) out.missing_files.push_back("config.json");
    if (!out.has_index) out.missing_files.push_back("model.safetensors.index.json");

    if (out.has_index) {
        std::ifstream index_file(dir / "model.safetensors.index.json", std::ios::binary);
        require(static_cast<bool>(index_file), "failed to open local model.safetensors.index.json");
        const std::string json_text((std::istreambuf_iterator<char>(index_file)),
                                    std::istreambuf_iterator<char>());
        const auto weight_map = ManifestIndexParser(json_text).parse_weight_map();
        out.indexed_tensor_count = weight_map.size();
        std::set<std::string> unique_shards;
        for (const auto& [_, shard_rel] : weight_map) {
            unique_shards.insert(shard_rel);
        }
        out.expected_shard_count = unique_shards.size();
        for (const auto& shard_rel : unique_shards) {
            if (std::filesystem::exists(dir / shard_rel)) {
                ++out.present_shard_count;
            } else {
                out.missing_files.push_back(shard_rel);
            }
        }
    }

    std::sort(out.missing_files.begin(), out.missing_files.end());
    out.missing_files.erase(std::unique(out.missing_files.begin(), out.missing_files.end()),
                            out.missing_files.end());
    return out;
}

void test_local_qwen36_checkpoint() {
    const char* model_env = std::getenv("HOMEENGINE_OFFICIAL_MODEL_DIR");
    if (model_env == nullptr || *model_env == '\0') {
        std::cout << "LOCAL_QWEN36_PROBE: SKIPPED (set HOMEENGINE_OFFICIAL_MODEL_DIR)\n";
        return;
    }
    const std::filesystem::path local_dir = model_env;
    if (!std::filesystem::exists(local_dir)) {
        std::cout << "LOCAL_QWEN36_PROBE: SKIPPED (local checkpoint directory not found: "
                  << local_dir.string() << ")\n";
        return;
    }
    require(std::filesystem::is_directory(local_dir),
            "local Qwen3.6-35B-A3B path exists but is not a directory");

    const auto expected = inspect_local_manifest(local_dir);
    require(expected.has_index && expected.expected_shard_count > 0,
            "local Qwen3.6-35B-A3B must have a valid model.safetensors.index.json");
    const bool expected_complete =
        expected.has_config && expected.has_index && expected.missing_files.empty();

    const auto probe = homeengine::runtime::probe_qwen38_checkpoint(local_dir);
    require(probe.resolved_dir == local_dir,
            "local Qwen3.6-35B-A3B resolved_dir mismatch");
    require(!probe.ready_for_inference,
            "Qwen3.6-35B-A3B must remain ready_for_inference=false without MoE runtime");
    require(probe.indexed_tensor_count == expected.indexed_tensor_count,
            "local Qwen3.6-35B-A3B indexed_tensor_count mismatch against manifest");
    require(probe.expected_shard_count == expected.expected_shard_count,
            "local Qwen3.6-35B-A3B expected_shard_count mismatch against manifest");
    require(probe.present_shard_count == expected.present_shard_count,
            "local Qwen3.6-35B-A3B present_shard_count mismatch against filesystem");
    require(probe.missing_files == expected.missing_files,
            "local Qwen3.6-35B-A3B missing_files mismatch against manifest");

    if (expected.has_config) {
        require(probe.family_detected &&
                    probe.info.family == homeengine::runtime::Qwen38ModelFamily::Qwen36_35B_A3B,
                "local Qwen3.6-35B-A3B family must be detected");
        require(probe.info.model_type == "qwen3_5_moe" &&
                    probe.info.architecture == "Qwen3_5MoeForConditionalGeneration",
                "local Qwen3.6-35B-A3B metadata mismatch");
        require(probe.info.weight_format == homeengine::runtime::Qwen38WeightFormat::Bf16,
                "local Qwen3.6-35B-A3B must be identified as BF16");
        require(probe.info.hidden_size == 2048 && probe.info.vocab_size == 248320 &&
                    probe.info.num_hidden_layers == 40 &&
                    probe.info.num_attention_heads == 16 && probe.info.num_key_value_heads == 2 &&
                    probe.info.head_dim == 256 &&
                    probe.info.linear_num_key_heads == 16 && probe.info.linear_key_head_dim == 128 &&
                    probe.info.linear_num_value_heads == 32 && probe.info.linear_value_head_dim == 128 &&
                    probe.info.linear_conv_kernel_dim == 4 && probe.info.full_attention_interval == 4 &&
                    probe.info.rms_norm_eps == 1e-6f &&
                    probe.info.num_experts == 256 && probe.info.num_experts_per_tok == 8 &&
                    probe.info.moe_intermediate_size == 512 &&
                    probe.info.shared_expert_intermediate_size == 512 &&
                    probe.info.has_shared_expert &&
                    probe.info.exl3_h128_aligned && probe.info.tp2_compatible &&
                    std::count(probe.info.layer_kinds.begin(), probe.info.layer_kinds.end(),
                               homeengine::runtime::Qwen38CheckpointLayerKind::Gdn) == 30 &&
                    std::count(probe.info.layer_kinds.begin(), probe.info.layer_kinds.end(),
                               homeengine::runtime::Qwen38CheckpointLayerKind::FullAttention) == 10,
                "local Qwen3.6-35B-A3B config-populated dimensions mismatch");
    }

    if (expected_complete) {
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Ready,
                "complete local Qwen3.6-35B-A3B must be reported as Ready");
        require(probe.schema_valid && probe.loadable && probe.validation_errors.empty(),
                "complete local Qwen3.6-35B-A3B must be schema_valid, loadable, and error-free");

        const auto info = homeengine::runtime::inspect_qwen38_checkpoint(local_dir);
        require(info.family == homeengine::runtime::Qwen38ModelFamily::Qwen36_35B_A3B &&
                    info.weight_format == homeengine::runtime::Qwen38WeightFormat::Bf16 &&
                    info.hidden_size == 2048 && info.vocab_size == 248320 &&
                    info.num_hidden_layers == 40 && info.num_experts == 256 &&
                    info.num_experts_per_tok == 8 && info.exl3_h128_aligned &&
                    info.tp2_compatible,
                "inspect_qwen38_checkpoint returned inconsistent info for complete local checkpoint");
    } else {
        require(probe.status == homeengine::runtime::Qwen38CheckpointStatus::Incomplete,
                "incomplete local Qwen3.6-35B-A3B must be reported as Incomplete");
        require(!probe.loadable && !probe.schema_valid,
                "local incomplete checkpoint must not be loadable or schema_valid");
        require(probe.validation_errors.size() == 1,
                "local incomplete checkpoint present shards must have zero schema errors");

        bool threw = false;
        try {
            (void)homeengine::runtime::inspect_qwen38_checkpoint(local_dir);
        } catch (const std::exception& err) {
            const std::string msg = err.what();
            threw = (!expected.has_config || msg.find("config.json") == std::string::npos) &&
                    msg.find(expected.missing_files.front()) != std::string::npos;
        }
        require(threw, "inspect_qwen38_checkpoint must reject local incomplete checkpoint");
    }

    std::cout << std::boolalpha
              << "LOCAL_QWEN36_PROBE: status=" << status_name(probe.status)
              << " family=Qwen36_35B_A3B format=Bf16"
              << " shards=" << probe.present_shard_count << '/' << probe.expected_shard_count
              << " missing=" << probe.missing_files.size()
              << " schema_valid=" << probe.schema_valid
              << " loadable=" << probe.loadable
              << " ready_for_inference=" << probe.ready_for_inference
              << " num_experts=" << probe.info.num_experts
              << " top_k=" << probe.info.num_experts_per_tok
              << " eps=" << probe.info.rms_norm_eps << '\n';
}

}  // namespace

int main() {
    try {
        test_valid_bf16_schema();
        test_valid_exl3_and_format_separation();
        test_invalid_layer_count_and_alternation();
        test_invalid_gdn_and_attention_dims();
        test_invalid_moe_and_lm_head();
        test_synthetic_incomplete_checkpoint();
        test_official_qwen36_config_shape();
        test_local_qwen36_checkpoint();
        std::cout << "QWEN36_35B_A3B_CHECKPOINT_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "QWEN36_35B_A3B_CHECKPOINT_TEST_STATUS: FAIL: " << err.what() << '\n';
        return 1;
    }
}
