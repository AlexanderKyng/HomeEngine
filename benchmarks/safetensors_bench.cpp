#include "homeengine/safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) {
        std::cerr << "Usage: safetensors_bench <shard.safetensors> [tensor_name] [iterations]\n";
        return 2;
    }
    try {
        const homeengine::safetensors::File file(argv[1]);
        const homeengine::safetensors::TensorInfo* selected = nullptr;
        if (argc >= 3) selected = &file.tensor(argv[2]);
        else selected = &*std::max_element(file.tensors().begin(), file.tensors().end(),
            [](const auto& a, const auto& b) { return a.byte_size < b.byte_size; });
        const int iterations = argc == 4 ? std::stoi(argv[3]) : 3;
        if (iterations < 1 || iterations > 100) throw std::runtime_error("iterations must be between 1 and 100");
        std::vector<double> seconds;
        seconds.reserve(static_cast<std::size_t>(iterations));
        std::size_t checksum = 0;
        for (int i = 0; i < iterations; ++i) {
            file.advise_drop_cache(selected->name);
            const auto begin = std::chrono::steady_clock::now();
            auto tensor = file.load_cpu(selected->name);
            const auto end = std::chrono::steady_clock::now();
            if (!tensor.empty()) checksum ^= std::to_integer<unsigned char>(tensor.front()) + tensor.size();
            seconds.push_back(std::chrono::duration<double>(end - begin).count());
        }
        std::sort(seconds.begin(), seconds.end());
        const double median = seconds[seconds.size() / 2];
        const double mib = static_cast<double>(selected->byte_size) / (1024.0 * 1024.0);
        std::cout << "file=" << file.path() << " tensor=" << selected->name << " dtype=" << homeengine::safetensors::dtype_name(selected->dtype)
                  << " bytes=" << selected->byte_size << " iterations=" << iterations
                  << " median_seconds=" << median << " median_MiB_s=" << mib / median
                  << " cache_drop_hint=posix_fadvise_DONTNEED checksum=" << checksum << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "safetensors_bench: " << error.what() << '\n';
        return 1;
    }
}
