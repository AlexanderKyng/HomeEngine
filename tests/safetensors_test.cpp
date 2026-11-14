#include "homeengine/safetensors.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class Fixture {
public:
    explicit Fixture(const std::string& header, const std::vector<unsigned char>& payload = {}) {
        path = std::filesystem::temp_directory_path() /
            ("homeengine-safetensors-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
        std::ofstream out(path, std::ios::binary);
        const std::uint64_t size = header.size();
        for (int i = 0; i < 8; ++i) out.put(static_cast<char>((size >> (i * 8)) & 0xff));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        for (const auto byte : payload) out.put(static_cast<char>(byte));
    }
    ~Fixture() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    std::filesystem::path path;
};

void expect_rejected(const std::string& header, const std::vector<unsigned char>& payload = {}) {
    Fixture fixture(header, payload);
    bool rejected = false;
    try { homeengine::safetensors::File file(fixture.path.string()); }
    catch (const std::exception&) { rejected = true; }
    if (!rejected) throw std::runtime_error("malformed Safetensors fixture was accepted");
}

void run() {
    using namespace homeengine::safetensors;
    Fixture fixture(
        R"({"__metadata__":{"format":"pt"},"q.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"token_ids":{"dtype":"U8","shape":[3],"data_offsets":[8,11]}})",
        {0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0xaa,0xbb,0xcc});
    File file(fixture.path.string());
    if (file.tensors().size() != 2 || file.payload_size() != 11) throw std::runtime_error("tensor inventory mismatch");
    const auto& weight = file.tensor("q.weight");
    if (weight.dtype != DType::BF16 || weight.shape != std::vector<std::uint64_t>{2, 2} || weight.byte_size != 8)
        throw std::runtime_error("BF16 tensor metadata mismatch");
    const auto data = file.load_cpu("q.weight");
    if (data.size() != 8 || std::to_integer<unsigned char>(data.front()) != 1 ||
        std::to_integer<unsigned char>(data.back()) != 8) throw std::runtime_error("CPU tensor payload mismatch");
    if (dtype_size(DType::F64) != 8 || dtype_size(DType::F8_E4M3) != 1 || dtype_name(DType::Bool) != "BOOL")
        throw std::runtime_error("dtype table mismatch");

    expect_rejected(R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})", {0,0,0,0});
    expect_rejected(R"({"x":{"dtype":"BF16","shape":[18446744073709551615,2],"data_offsets":[0,0]}})");
    expect_rejected(R"({"x":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}})", {0,0,0,0});
    expect_rejected(R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}})", {0,0,0});
    expect_rejected(R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", {0,0});
    expect_rejected(R"({"x":{"dtype":"U8","dtype":"U8","shape":[1],"data_offsets":[0,1]}})", {0});
}

}  // namespace

int main() {
    try {
        run();
        std::cout << "SAFETENSORS_TEST_STATUS: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "SAFETENSORS_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
