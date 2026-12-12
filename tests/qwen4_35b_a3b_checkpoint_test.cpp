// Recognizes and validates the local Qwen4-35B-A3B (qwen4_moe) checkpoint for the
// native looped runtime: family, dimensions, HC/PLE/indexer fields, layer pattern,
// and weight format. Reads only config.json + safetensors headers (no weight IO).
//
// Checkpoint dir: --dir PATH or HOMEENGINE_QWEN4_MODEL_DIR.

#include "homeengine/qwen38_checkpoint.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace homeengine::runtime;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string dir;
        if (const char* env = std::getenv("HOMEENGINE_QWEN4_MODEL_DIR")) dir = env;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--dir" && i + 1 < argc) dir = argv[++i];
        }
        if (dir.empty()) {
            std::cout << "qwen4_35b_a3b_checkpoint_test: skipped (pass --dir or set HOMEENGINE_QWEN4_MODEL_DIR)\n";
            return 0;
        }
        const auto report = probe_qwen38_checkpoint(dir);
        require(report.status == Qwen38CheckpointStatus::Ready,
                "status not Ready: " + std::to_string(static_cast<int>(report.status)) + " " +
                    (report.validation_errors.empty() ? "" : report.validation_errors.front()));
        require(report.info.family == Qwen38ModelFamily::Qwen4_35B_A3B, "family must be Qwen4_35B_A3B");
        require(report.info.model_type == "qwen4_moe", "model_type qwen4_moe");
        const auto& info = report.info;
        require(info.hidden_size == 2048 && info.vocab_size == 248320 && info.num_hidden_layers == 40,
                "core dims");
        require(info.num_attention_heads == 16 && info.num_key_value_heads == 2 && info.head_dim == 256,
                "QSA dims");
        require(info.linear_num_key_heads == 16 && info.linear_key_head_dim == 128 &&
                    info.linear_num_value_heads == 32 && info.linear_value_head_dim == 128,
                "GDN dims");
        require(info.num_experts == 256 && info.num_experts_per_tok == 8 &&
                    info.moe_intermediate_size == 512 && info.shared_expert_intermediate_size == 512,
                "MoE dims");
        require(info.has_hyper_connections && info.hc_count == 4 && info.hc_lowrank == 256, "HC fields");
        require(info.has_ple && info.ple_layer_ids == std::vector<int>{2}, "PLE at 1-based layer 2");
        require(info.mtp_num_hidden_layers == 1 && info.max_position_embeddings == 1048576, "MTP/context");
        require(info.indexer_n_heads == 4 && info.indexer_head_dim == 128 && info.indexer_kv_heads == 1 &&
                    info.indexer_compress_ratio == 4 && info.indexer_budget == 2048 && info.ngram_size == 3,
                "QSA indexer fields");
        require(info.layer_kinds.size() == 40, "40 layer kinds");
        for (int l = 0; l < 40; ++l) {
            const bool want_full = (l % 4) == 3;
            require((info.layer_kinds[l] == Qwen38CheckpointLayerKind::FullAttention) == want_full,
                    "3-GDN/1-QSA pattern at layer " + std::to_string(l));
        }
        require(info.weight_format == Qwen38WeightFormat::Bf16 || info.weight_format == Qwen38WeightFormat::Exl3,
                "weight format must be BF16 or EXL3");
        require(info.partial_rotary_factor == 0.25 && info.rope_theta == 10000000.0,
                "RoPE parameters read from config.json");
        require(report.schema_valid && report.loadable, "schema valid + loadable");

        // Verify non-default partial_rotary_factor and rope_theta are parsed from config.json.
        {
            namespace fs = std::filesystem;
            const fs::path tmp = fs::temp_directory_path() / "homeengine_qwen4_rope_cfg_test";
            fs::remove_all(tmp);
            fs::create_directories(tmp);
            {
                std::ifstream src(fs::path(dir) / "config.json");
                std::string text((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
                const auto replace_all = [&](const std::string& from, const std::string& to) {
                    std::size_t pos = 0;
                    while ((pos = text.find(from, pos)) != std::string::npos) {
                        text.replace(pos, from.size(), to);
                        pos += to.size();
                    }
                };
                replace_all("\"partial_rotary_factor\": 0.25", "\"partial_rotary_factor\": 0.5");
                replace_all("\"rope_theta\": 10000000", "\"rope_theta\": 5000000");
                std::ofstream dst(tmp / "config.json");
                dst << text;
            }
            const auto custom = probe_qwen38_checkpoint(tmp);
            fs::remove_all(tmp);
            require(custom.family_detected && custom.info.family == Qwen38ModelFamily::Qwen4_35B_A3B,
                    "custom config family");
            require(custom.info.partial_rotary_factor == 0.5 && custom.info.rope_theta == 5000000.0,
                    "custom partial_rotary_factor / rope_theta from config.json");
        }
        // The full text runtime for qwen4_moe is being wired on the experiment branch;
        // ready_for_inference stays false until the EXL3 path lands (LIN-59).
        std::cout << "QWEN4_35B_A3B_CHECKPOINT_TEST_STATUS: PASS"
                  << " family=qwen4_moe layers=40 hidden=2048 hc=4 ple=[2] experts=256/8"
                  << " format=" << (info.weight_format == Qwen38WeightFormat::Exl3 ? "EXL3" : "BF16") << " tensors=" << report.indexed_tensor_count
                  << " shards=" << report.present_shard_count << "/" << report.expected_shard_count << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "QWEN4_35B_A3B_CHECKPOINT_TEST_STATUS: FAIL (" << e.what() << ")\n";
        return 1;
    }
}
