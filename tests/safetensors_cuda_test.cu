#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/safetensors.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
class Fixture {
public:
    Fixture() {
        path = std::filesystem::temp_directory_path() /
            ("homeengine-safetensors-gpu-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
        const std::string header = R"({"x":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}})";
        std::ofstream out(path, std::ios::binary);
        const std::uint64_t size = header.size();
        for (int i = 0; i < 8; ++i) out.put(static_cast<char>((size >> (8 * i)) & 0xff));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        for (unsigned char i = 1; i <= 8; ++i) out.put(static_cast<char>(i));
    }
    ~Fixture() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    std::filesystem::path path;
};
}

int main(int argc, char** argv) {
    try {
        if (argc != 1 && argc != 3) throw std::runtime_error("usage: safetensors_cuda_test [shard.safetensors tensor_name]");
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw std::runtime_error("no CUDA device available");
        if (argc == 3) {
            homeengine::safetensors::File file(argv[1]);
            const auto& info = file.tensor(argv[2]);
            const std::size_t bytes = static_cast<std::size_t>(info.byte_size);
            homeengine::cuda::DeviceBufferPool pool(0, {bytes});
            auto lease = file.load_cuda(info.name, pool);
            const auto expected = file.load_cpu(info.name);
            std::vector<std::byte> actual(bytes);
            if (cudaMemcpy(actual.data(), lease.data(), bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("device-to-host verification copy failed");
            if (actual != expected) throw std::runtime_error("real checkpoint GPU tensor differs from CPU source");
            std::cout << "SAFETENSORS_CUDA_REAL_CHECK_STATUS: PASS bytes=" << bytes << '\n';
        } else {
            Fixture fixture;
            homeengine::safetensors::File file(fixture.path.string());
            homeengine::cuda::DeviceBufferPool pool(0, {8});
            auto lease = file.load_cuda("x", pool);
            std::vector<unsigned char> result(8);
            if (cudaMemcpy(result.data(), lease.data(), result.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("device-to-host verification copy failed");
            for (std::size_t i = 0; i < result.size(); ++i)
                if (result[i] != i + 1) throw std::runtime_error("GPU tensor payload mismatch");
            std::cout << "SAFETENSORS_CUDA_TEST_STATUS: PASS\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "SAFETENSORS_CUDA_TEST_STATUS: FAIL: " << error.what() << '\n';
        return 1;
    }
}
