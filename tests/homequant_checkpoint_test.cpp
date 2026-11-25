#include "homeengine/homequant_checkpoint.hpp"
#include "homeengine/qwen38_checkpoint.hpp"

#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void write_safetensors(const std::filesystem::path& path,
                       const std::string& header,
                       const std::vector<std::byte>& payload) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("could not create test Safetensors file");
    const auto header_size = static_cast<std::uint64_t>(header.size());
    std::array<char, sizeof(header_size)> size_bytes{};
    for (std::size_t i = 0; i < size_bytes.size(); ++i)
        size_bytes[i] = static_cast<char>((header_size >> (i * 8)) & 0xffu);
    output.write(size_bytes.data(), static_cast<std::streamsize>(size_bytes.size()));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    if (!output) throw std::runtime_error("could not write test Safetensors file");
}

void run() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path() /
                      ("homequant-checkpoint-test-" + std::to_string(nonce));
    std::filesystem::create_directories(root);
    try {
        write_safetensors(root / "weight.safetensors",
            R"({"packed":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"scales":{"dtype":"F32","shape":[1,1],"data_offsets":[3,7]}})",
            {std::byte{0x01}, std::byte{0x02}, std::byte{0x03},
             std::byte{0x00}, std::byte{0x00}, std::byte{0x80}, std::byte{0x3f}});
        write_safetensors(root / "norm.safetensors",
            R"({"tensor":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
            {std::byte{0x00}, std::byte{0x00}, std::byte{0x80}, std::byte{0x3f},
             std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x40}});
        {
            std::ofstream manifest(root / "manifest.json");
            manifest << R"({"format":"homequant.model","version":1,"calibration":{"alpha":0.5,"epsilon":1e-05},"entries":{"layer.weight":{"kind":"quantized_linear_weight","file":"weight.safetensors","shape":[1,4],"group_size":4,"packing":"int6-twos-complement-le-4x3","codes":"symmetric-int6-minus31-to31","activation":"dynamic-symmetric-per-token-int8"},"layer.norm":{"kind":"excluded_tensor","file":"norm.safetensors","shape":[2],"dtype":"torch.float32"}}})";
        }
        // An unreferenced file must never be indexed by manifest loading.
        { std::ofstream ignored(root / ".unreferenced.safetensors"); ignored << "not a safetensors file"; }

        homeengine::runtime::HomeQuantCheckpointStore store(root);
        require(store.contains("layer.weight"), "manifest weight was not indexed");
        require(!store.contains("unreferenced"), "unreferenced file was indexed");
        const auto& weight = store.info("layer.weight");
        require(weight.kind == homeengine::runtime::HomeQuantTensorKind::QuantizedLinearWeight,
                "quantized kind was not parsed");
        require(weight.shape == std::vector<std::uint64_t>{1, 4}, "weight shape was not parsed");
        require(store.payload_info("layer.weight", homeengine::runtime::HomeQuantPayload::Packed).byte_size == 3,
                "packed payload metadata is wrong");
        require(store.payload_info("layer.weight", homeengine::runtime::HomeQuantPayload::Scales).dtype ==
                    homeengine::safetensors::DType::F32,
                "scale payload dtype is wrong");
        const auto packed = store.load_cpu("layer.weight", homeengine::runtime::HomeQuantPayload::Packed);
        require(packed.size() == 3 && packed[0] == std::byte{0x01} && packed[2] == std::byte{0x03},
                "packed payload bytes are wrong");
        const auto norm = store.load_cpu("layer.norm");
        require(norm.size() == 8 && norm[2] == std::byte{0x80}, "excluded tensor payload is wrong");
        std::array<std::byte, 2> range{};
        store.load_cpu_range("layer.weight", homeengine::runtime::HomeQuantPayload::Packed, 1, range.size(), range.data());
        require(range[0] == std::byte{0x02} && range[1] == std::byte{0x03}, "payload range read is wrong");
        std::filesystem::remove_all(root);
    } catch (...) {
        std::filesystem::remove_all(root);
        throw;
    }
}

void run_checkpoint(const std::filesystem::path& checkpoint) {
    using namespace homeengine;
    const auto model = runtime::inspect_qwen38_homequant_checkpoint(checkpoint);
    require(model.family == runtime::Qwen38ModelFamily::Qwen38_27B &&
                model.num_hidden_layers == 64 && model.intermediate_size == 17408,
            "HomeQuant checkpoint architecture validation is wrong");
    runtime::HomeQuantCheckpointStore store(checkpoint);
    const auto& projection = store.info("model.language_model.layers.0.mlp.gate_proj.weight");
    require(projection.kind == runtime::HomeQuantTensorKind::QuantizedLinearWeight,
            "checkpoint gate projection kind is wrong");
    require(projection.shape == std::vector<std::uint64_t>{17408, 5120},
            "checkpoint gate projection shape is wrong");
    const auto& packed = store.payload_info(projection.name, runtime::HomeQuantPayload::Packed);
    require(packed.dtype == safetensors::DType::U8 && packed.shape == std::vector<std::uint64_t>{17408ULL * 5120 * 3 / 4},
            "checkpoint gate packed payload metadata is wrong");
    const auto& scales = store.payload_info(projection.name, runtime::HomeQuantPayload::Scales);
    require(scales.dtype == safetensors::DType::F32 && scales.shape == std::vector<std::uint64_t>{17408, 1},
            "checkpoint gate scale payload metadata is wrong");
    std::array<float, 4> scale_values{};
    store.load_cpu_range(projection.name, runtime::HomeQuantPayload::Scales, 0,
                         sizeof(scale_values), scale_values.data());
    for (const auto scale : scale_values)
        require(std::isfinite(scale) && scale > 0.0f, "checkpoint contains an invalid weight scale");

    const auto& embedding = store.info("model.language_model.embed_tokens.weight");
    require(embedding.dtype == safetensors::DType::BF16 &&
                embedding.shape == std::vector<std::uint64_t>{248320, 5120},
            "checkpoint embedding metadata is wrong");
    const auto& norm = store.info("model.language_model.layers.0.input_layernorm.weight");
    require(norm.dtype == safetensors::DType::F32 && norm.shape == std::vector<std::uint64_t>{5120},
            "checkpoint SmoothQuant RMSNorm metadata is wrong");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--checkpoint") run_checkpoint(argv[2]);
        else run();
        std::cout << "HOMEQUANT_CHECKPOINT_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "HOMEQUANT_CHECKPOINT_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
