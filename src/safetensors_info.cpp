#include "homeengine/safetensors.hpp"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: safetensors_info <shard.safetensors>\n";
        return 2;
    }
    try {
        const homeengine::safetensors::File file(argv[1]);
        std::cout << "file=" << file.path() << " payload_bytes=" << file.payload_size() << " tensors=" << file.tensors().size() << '\n';
        for (const auto& tensor : file.tensors()) {
            std::cout << tensor.name << '\t' << homeengine::safetensors::dtype_name(tensor.dtype) << '\t' << '[';
            for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << tensor.shape[i];
            }
            std::cout << "]\t" << tensor.byte_size << " bytes\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "safetensors_info: " << error.what() << '\n';
        return 1;
    }
}
