#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace homeengine::cuda {
class BufferLease;
class DeviceBufferPool;
}

namespace homeengine::safetensors {

enum class DType {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    F8_E4M3,
    F8_E5M2,
};

[[nodiscard]] std::string_view dtype_name(DType dtype) noexcept;
[[nodiscard]] std::size_t dtype_size(DType dtype) noexcept;

struct TensorInfo {
    std::string name;
    DType dtype{};
    std::vector<std::uint64_t> shape;
    std::uint64_t data_offset = 0;
    std::uint64_t byte_size = 0;
};

// Opens one Safetensors shard, maps it read-only, and validates the complete
// header, every tensor's byte size, and the contiguous non-overlapping payload.
class File {
public:
    explicit File(std::string path);
    ~File();

    File(const File&) = delete;
    File& operator=(const File&) = delete;
    File(File&&) noexcept;
    File& operator=(File&&) noexcept;

    [[nodiscard]] const std::string& path() const noexcept;
    [[nodiscard]] std::uint64_t payload_size() const noexcept;
    [[nodiscard]] const std::vector<TensorInfo>& tensors() const noexcept;
    [[nodiscard]] bool contains(std::string_view name) const noexcept;
    [[nodiscard]] const TensorInfo& tensor(std::string_view name) const;

    // Copies only the selected tensor into an owning CPU buffer.
    [[nodiscard]] std::vector<std::byte> load_cpu(std::string_view name) const;

    // Copies a byte range of a selected tensor into caller-provided CPU memory.
    void load_cpu_range(std::string_view name,
                        std::uint64_t byte_offset,
                        std::size_t byte_size,
                        void* dst) const;

    // Drops cached pages for this tensor where supported by the filesystem.
    // This is a best-effort hint used by the SSD benchmark, not a guarantee.
    void advise_drop_cache(std::string_view name) const noexcept;

    // Acquires a pool lease, checks capacity/device, and synchronously copies
    // the selected tensor from the mapped shard into the lease.
    [[nodiscard]] cuda::BufferLease load_cuda(std::string_view name,
                                              cuda::DeviceBufferPool& pool) const;

    // Acquires a pool lease and synchronously copies a byte range of a mapped
    // tensor into the lease without loading the entire tensor.
    [[nodiscard]] cuda::BufferLease load_cuda_range(std::string_view name,
                                                    std::uint64_t byte_offset,
                                                    std::size_t byte_size,
                                                    cuda::DeviceBufferPool& pool) const;

private:
    struct Impl;
    [[nodiscard]] const std::byte* payload_data(std::uint64_t offset) const noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace homeengine::safetensors
