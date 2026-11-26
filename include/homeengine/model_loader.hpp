#pragma once

#include "homeengine/cuda_buffer_pool.hpp"
#include "homeengine/safetensors.hpp"
#include "homeengine/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace homeengine::runtime {

// Multi-shard Safetensors checkpoint store with lazy shard mapping,
// strict shape/dtype validation, and bounded slice loading.
class CheckpointStore {
public:
    // Opens a checkpoint directory.
    // - If shard_files is non-empty, indexes only those relative/absolute shard files.
    // - Otherwise, uses model.safetensors.index.json if present, or scans *.safetensors.
    explicit CheckpointStore(std::filesystem::path checkpoint_dir,
                             std::vector<std::string> shard_files = {});
    ~CheckpointStore();

    CheckpointStore(const CheckpointStore&) = delete;
    CheckpointStore& operator=(const CheckpointStore&) = delete;
    CheckpointStore(CheckpointStore&&) noexcept;
    CheckpointStore& operator=(CheckpointStore&&) noexcept;

    [[nodiscard]] const std::filesystem::path& root_dir() const noexcept;
    [[nodiscard]] bool contains(std::string_view name) const;
    [[nodiscard]] const safetensors::TensorInfo& info(std::string_view name) const;
    [[nodiscard]] const std::filesystem::path& shard_path(std::string_view name) const;

    void validate_tensor(std::string_view name,
                         safetensors::DType expected_dtype,
                         std::initializer_list<std::uint64_t> expected_shape) const;

    [[nodiscard]] std::vector<std::byte> load_cpu(std::string_view name) const;

    void load_cpu_range(std::string_view name,
                        std::uint64_t byte_offset,
                        std::size_t byte_size,
                        void* dst) const;

    [[nodiscard]] cuda::DeviceTensor load_device(std::string_view name,
                                                 cuda::DeviceBufferPool& pool) const;

    [[nodiscard]] cuda::DeviceTensor load_device_range(std::string_view name,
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
