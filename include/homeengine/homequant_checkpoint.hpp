#pragma once

#include "homeengine/safetensors.hpp"
#include "homeengine/tensor.hpp"

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace homeengine::runtime {

enum class HomeQuantTensorKind { QuantizedLinearWeight, ExcludedTensor };
enum class HomeQuantPayload { Tensor, Packed, Scales };

struct HomeQuantTensorInfo {
    std::string name;
    std::string file;
    HomeQuantTensorKind kind{};
    safetensors::DType dtype{};
    std::vector<std::uint64_t> shape;
    int group_size = 0;
};

// Reads only files referenced by a HomeQuant manifest. Safetensors payloads
// are opened lazily and retain their generic keys (`tensor`, `packed`, `scales`).
class HomeQuantCheckpointStore {
public:
    explicit HomeQuantCheckpointStore(std::filesystem::path checkpoint_dir);
    ~HomeQuantCheckpointStore();

    HomeQuantCheckpointStore(const HomeQuantCheckpointStore&) = delete;
    HomeQuantCheckpointStore& operator=(const HomeQuantCheckpointStore&) = delete;

    [[nodiscard]] const std::filesystem::path& root_dir() const noexcept;
    [[nodiscard]] bool contains(std::string_view name) const;
    [[nodiscard]] const HomeQuantTensorInfo& info(std::string_view name) const;
    [[nodiscard]] const safetensors::TensorInfo& payload_info(
        std::string_view name, HomeQuantPayload payload) const;

    [[nodiscard]] std::vector<std::byte> load_cpu(
        std::string_view name, HomeQuantPayload payload = HomeQuantPayload::Tensor) const;
    void load_cpu_range(std::string_view name,
                        HomeQuantPayload payload,
                        std::uint64_t byte_offset,
                        std::size_t byte_size,
                        void* dst) const;
    [[nodiscard]] cuda::DeviceTensor load_device(
        std::string_view name,
        HomeQuantPayload payload,
        cuda::DeviceBufferPool& pool) const;
    [[nodiscard]] cuda::DeviceTensor load_device_range(
        std::string_view name,
        HomeQuantPayload payload,
        safetensors::DType dtype,
        std::vector<std::int64_t> shape,
        std::uint64_t byte_offset,
        std::size_t byte_size,
        cuda::DeviceBufferPool& pool) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::runtime
